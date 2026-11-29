#pragma once
#include <atomic>
#include <memory>
#include <map>
#include <gz/rendering/Scene.hh>
#include <gz/rendering/Camera.hh>
#include <gz/rendering/Light.hh>
#include <gz/math/Color.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/stringmsg.pb.h>
namespace dash {
class FogPass;
// Called only on the owning render thread. Transport callbacks only set atomics.
class WeatherRenderer {
 public:
  std::atomic<int> requested{0}, applied{-1}, cameras{0}, headlights{0};
  void Render();
 private:
  gz::rendering::ScenePtr scene;
  gz::math::Color ambient, background;
  struct LightDefaults { gz::math::Color diffuse, specular; double intensity; };
  std::map<std::string, LightDefaults> defaults;
  std::map<unsigned int, std::weak_ptr<FogPass>> passes;
};
}
