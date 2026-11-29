// Small C ABI for the Python Qt window; keeps Gazebo discovery alive across calls.
#include <gz/transport/Node.hh>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/msgs/world_control.pb.h>
#include <gz/msgs/boolean.pb.h>
#include <google/protobuf/text_format.h>
#include <mutex>
#include <cstring>
#include <string>

extern "C" int dash_weather_request(const char *service,const char *requestType,
    const char *responseType,const char *text,char *output,size_t capacity) {
  static gz::transport::Node transport;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  auto write=[&](const std::string &value) {
    if (capacity) {std::strncpy(output,value.c_str(),capacity-1);output[capacity-1]=0;}
  };
  try {
    gz::msgs::StringMsg stringRequest,stringResponse;
    gz::msgs::WorldControl worldRequest;
    gz::msgs::Boolean boolResponse;
    google::protobuf::Message *request=std::string(requestType)=="gz.msgs.WorldControl" ?
      static_cast<google::protobuf::Message*>(&worldRequest) : static_cast<google::protobuf::Message*>(&stringRequest);
    google::protobuf::Message *response=std::string(responseType)=="gz.msgs.Boolean" ?
      static_cast<google::protobuf::Message*>(&boolResponse) : static_cast<google::protobuf::Message*>(&stringResponse);
    if (!google::protobuf::TextFormat::ParseFromString(text,request)) {write("Invalid request");return -1;}
    bool success=false;
    bool called=transport.Request(service,*request,9000,*response,success);
    if (!called || !success) {write("Gazebo service not available: "+std::string(service));return 0;}
    write(response->DebugString());return 1;
  } catch (const std::exception &error) {write(error.what());return -1;}
}
