#include "WeatherRenderer.hh"
#include <chrono>
#include <thread>
#include <mutex>
#include <sstream>
#include <iomanip>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/Util.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/sim/EventManager.hh>
#include <gz/sim/rendering/Events.hh>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/world_control.pb.h>
namespace dash {
class WeatherServer : public gz::sim::System, public gz::sim::ISystemConfigure, public gz::sim::ISystemPostUpdate, public gz::sim::ISystemReset {
  WeatherRenderer renderer;
  gz::transport::Node transport;
  gz::transport::Node::Publisher state;
  gz::common::ConnectionPtr connection;
  gz::sim::EventManager *events{};
  std::atomic<bool> paused{false};
  std::atomic<uint64_t> stateCode{0};
  std::mutex poseMutex, transitionMutex;
  gz::math::Pose3d egoPose, leadPose;
  int64_t simulationTime=0;
  std::chrono::steady_clock::time_point lastPublish{};
 public:
  void Configure(const gz::sim::Entity&,const std::shared_ptr<const sdf::Element>&,
                 gz::sim::EntityComponentManager&,gz::sim::EventManager &eventManager) override {
    events=&eventManager;
    state=transport.Advertise<gz::msgs::StringMsg>("/environment/state");
    connection=events->Connect<gz::sim::events::PreRender>([this]{renderer.Render();});
    transport.Advertise("/environment/set_mode",&WeatherServer::SetMode,this);
    transport.Advertise("/environment/status",&WeatherServer::Status,this);
  }
  void Reset(const gz::sim::UpdateInfo&,gz::sim::EntityComponentManager&) override {
    renderer.requested=0;
    stateCode=(((stateCode.load()>>2)+1)<<2);
    gz::msgs::StringMsg message;message.set_data(std::to_string(stateCode.load()));state.Publish(message);
  }
  bool Status(const gz::msgs::StringMsg&,gz::msgs::StringMsg &reply) {
    std::lock_guard<std::mutex> lock(poseMutex);
    std::ostringstream out;out<<std::setprecision(17);
    out<<"{\"mode\":"<<renderer.applied<<",\"paused\":"<<(paused?"true":"false")
       <<",\"sim_time_ns\":"<<simulationTime<<",\"position\":["<<egoPose.Pos().X()<<","<<egoPose.Pos().Y()<<","<<egoPose.Pos().Z()
       <<"],\"rotation\":["<<egoPose.Rot().Roll()<<","<<egoPose.Rot().Pitch()<<","<<egoPose.Rot().Yaw()
       <<"],\"lead_position\":["<<leadPose.Pos().X()<<","<<leadPose.Pos().Y()<<","<<leadPose.Pos().Z()
       <<"],\"lead_yaw\":"<<leadPose.Rot().Yaw()<<",\"cameras\":"<<renderer.cameras<<",\"headlights\":"<<renderer.headlights<<"}";
    reply.set_data(out.str());return true;
  }

  bool SetMode(const gz::msgs::StringMsg &request,gz::msgs::Boolean &reply) {
    std::lock_guard<std::mutex> transitionLock(transitionMutex);
    int mode=request.data()=="fog" ? 1 : request.data()=="night" ? 2 : request.data()=="day" ? 0 : -1;
    if (mode<0) {reply.set_data(false);return true;}
    gz::msgs::WorldControl control;control.set_pause(true);
    gz::msgs::Boolean response;bool success=false;
    bool executed=transport.Request("/world/oval_course/control",control,3000,response,success);
    if (!executed || !success || !response.data()) {reply.set_data(false);return true;}
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while (!paused && std::chrono::steady_clock::now()<deadline) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!paused) {reply.set_data(false);return true;}
    if (mode!=0 && renderer.requested==mode) mode=0;
    renderer.requested=mode;
    stateCode=(((stateCode.load()>>2)+1)<<2)|mode;
    gz::msgs::StringMsg message;message.set_data(std::to_string(stateCode.load()));state.Publish(message);
    while (renderer.applied!=mode && std::chrono::steady_clock::now()<deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    reply.set_data(renderer.applied==mode);return true;
  }
  void PostUpdate(const gz::sim::UpdateInfo &info,const gz::sim::EntityComponentManager &ecm) override {
    paused=info.paused;
    {
      std::lock_guard<std::mutex> lock(poseMutex);
      auto ego=ecm.EntityByComponents(gz::sim::components::Name("dashbot"),gz::sim::components::Model());
      if (ego!=gz::sim::kNullEntity) egoPose=gz::sim::worldPose(ego,ecm);
      auto lead=ecm.EntityByComponents(gz::sim::components::Name("slow_vehicle"),gz::sim::components::Model());
      if (lead!=gz::sim::kNullEntity) leadPose=gz::sim::worldPose(lead,ecm);
      simulationTime=info.simTime.count();
    }
    if (renderer.requested!=renderer.applied) events->Emit<gz::sim::events::ForceRender>();
    auto now=std::chrono::steady_clock::now();
    if (now-lastPublish>std::chrono::milliseconds(200)) {
      gz::msgs::StringMsg message;message.set_data(std::to_string(stateCode.load()));state.Publish(message);
      lastPublish=now;
    }
  }
};
}
GZ_ADD_PLUGIN(dash::WeatherServer,gz::sim::System,dash::WeatherServer::ISystemConfigure,dash::WeatherServer::ISystemPostUpdate,dash::WeatherServer::ISystemReset)
