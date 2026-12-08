// Gazebo <-> Python adapter.
//
// Forwards Gazebo world truth to a single Python client over a local Unix socket as
// newline-delimited JSON, and applies world-control requests from the client.
//
//   adapter -> client  {"type":"pose","t":<sim s>,"name":"x500_0","p":[x,y,z],"q":[w,x,y,z]}
//                      {"type":"clock","t":<sim s>}            (~20 Hz of sim time)
//   client -> adapter  {"type":"set_pose","name":"ball","p":[x,y,z]}
//
// Poses come from /world/<w>/dynamic_pose/info, stamped with simulation time. Only the model
// named by --model is forwarded. Usage:
//   gz_adapter --world ballcatch_court --model x500_0 --socket /tmp/ballcatch_gz.sock

#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/clock.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/msgs/pose_v.pb.h>
#include <gz/transport/Node.hh>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_running{true};
std::mutex g_write_mutex;
std::atomic<int> g_client{-1};

void HandleSignal(int) { g_running = false; }

double Stamp(const gz::msgs::Header &h) {
  return static_cast<double>(h.stamp().sec()) + 1e-9 * h.stamp().nsec();
}

void Send(const std::string &line) {
  int fd = g_client.load();
  if (fd < 0) return;
  std::lock_guard<std::mutex> lock(g_write_mutex);
  const char *data = line.data();
  size_t left = line.size();
  while (left > 0) {
    ssize_t n = ::send(fd, data, left, MSG_NOSIGNAL);
    if (n <= 0) {
      g_client = -1;  // client went away; reader thread cleans up
      return;
    }
    data += n;
    left -= static_cast<size_t>(n);
  }
}

// Minimal extraction for the small fixed request schema; avoids a JSON dependency.
bool ExtractString(const std::string &s, const std::string &key, std::string &out) {
  auto k = s.find("\"" + key + "\"");
  if (k == std::string::npos) return false;
  auto q1 = s.find('"', s.find(':', k) + 1);
  auto q2 = s.find('"', q1 + 1);
  if (q1 == std::string::npos || q2 == std::string::npos) return false;
  out = s.substr(q1 + 1, q2 - q1 - 1);
  return true;
}

bool ExtractVec3(const std::string &s, const std::string &key, double v[3]) {
  auto k = s.find("\"" + key + "\"");
  if (k == std::string::npos) return false;
  auto b = s.find('[', k);
  if (b == std::string::npos) return false;
  return std::sscanf(s.c_str() + b, "[%lf ,%lf ,%lf", &v[0], &v[1], &v[2]) == 3;
}

}  // namespace

int main(int argc, char **argv) {
  std::string world = "ballcatch_court", model = "x500_0", socket_path = "/tmp/ballcatch_gz.sock";
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    if (a == "--world") world = argv[i + 1];
    else if (a == "--model") model = argv[i + 1];
    else if (a == "--socket") socket_path = argv[i + 1];
  }
  // No SA_RESTART: blocking accept()/recv() must return EINTR so the loops can exit.
  struct sigaction sa{};
  sa.sa_handler = HandleSignal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);

  gz::transport::Node node;
  const std::string pose_topic = "/world/" + world + "/dynamic_pose/info";
  const std::string clock_topic = "/world/" + world + "/clock";
  const std::string set_pose_service = "/world/" + world + "/set_pose";

  std::function<void(const gz::msgs::Pose_V &)> on_poses = [&](const gz::msgs::Pose_V &msg) {
    const double t = Stamp(msg.header());
    for (const auto &p : msg.pose()) {
      if (p.name() != model) continue;
      char buf[320];
      std::snprintf(buf, sizeof(buf),
                    "{\"type\":\"pose\",\"t\":%.6f,\"name\":\"%s\",\"p\":[%.6f,%.6f,%.6f],"
                    "\"q\":[%.6f,%.6f,%.6f,%.6f]}\n",
                    t, model.c_str(), p.position().x(), p.position().y(), p.position().z(),
                    p.orientation().w(), p.orientation().x(), p.orientation().y(),
                    p.orientation().z());
      Send(buf);
    }
  };
  double last_clock = -1.0;
  std::function<void(const gz::msgs::Clock &)> on_clock = [&](const gz::msgs::Clock &msg) {
    const double t = msg.sim().sec() + 1e-9 * msg.sim().nsec();
    if (t - last_clock < 0.05) return;
    last_clock = t;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "{\"type\":\"clock\",\"t\":%.6f}\n", t);
    Send(buf);
  };
  if (!node.Subscribe(pose_topic, on_poses) || !node.Subscribe(clock_topic, on_clock)) {
    std::fprintf(stderr, "[gz_adapter] failed to subscribe to %s\n", pose_topic.c_str());
    return 1;
  }

  ::unlink(socket_path.c_str());
  int server = ::socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(server, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
      ::listen(server, 1) != 0) {
    std::perror("[gz_adapter] socket");
    return 1;
  }
  std::fprintf(stderr, "[gz_adapter] world=%s model=%s socket=%s\n", world.c_str(), model.c_str(),
               socket_path.c_str());

  std::function<void(const gz::msgs::Boolean &, const bool)> on_reply =
      [](const gz::msgs::Boolean &, const bool) {};

  while (g_running) {
    int fd = ::accept(server, nullptr, nullptr);
    if (fd < 0) continue;
    g_client = fd;
    std::fprintf(stderr, "[gz_adapter] client connected\n");
    std::string buffer;
    char chunk[4096];
    while (g_running && g_client.load() == fd) {
      ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
      if (n <= 0) break;
      buffer.append(chunk, static_cast<size_t>(n));
      size_t nl;
      while ((nl = buffer.find('\n')) != std::string::npos) {
        std::string line = buffer.substr(0, nl);
        buffer.erase(0, nl + 1);
        std::string type, name;
        double p[3];
        if (ExtractString(line, "type", type) && type == "set_pose" &&
            ExtractString(line, "name", name) && ExtractVec3(line, "p", p)) {
          gz::msgs::Pose req;
          req.set_name(name);
          req.mutable_position()->set_x(p[0]);
          req.mutable_position()->set_y(p[1]);
          req.mutable_position()->set_z(p[2]);
          req.mutable_orientation()->set_w(1.0);
          node.Request(set_pose_service, req, on_reply);
        }
      }
    }
    g_client = -1;
    ::close(fd);
    std::fprintf(stderr, "[gz_adapter] client disconnected\n");
  }
  ::close(server);
  ::unlink(socket_path.c_str());
  return 0;
}
