#include "WeatherRenderer.hh"
#include <gz/gui/Application.hh>
#include <gz/gui/MainWindow.hh>
#include <gz/gui/GuiEvents.hh>
#include <gz/gui/Plugin.hh>
#include <gz/plugin/Register.hh>
#include <gz/msgs/boolean.pb.h>
#include <QGuiApplication>
#include <QScreen>
#include <QCursor>
#include <QQuickWindow>
#include <QQuickItem>
#include <QTimer>
#include <QFile>
#include <QJsonDocument>
#include <QJsonArray>
#include <QJsonObject>
#include <mutex>
#include <thread>
#include <chrono>
namespace dash {
class DashWeatherGui : public gz::gui::Plugin {
  Q_OBJECT
  WeatherRenderer renderer;
  gz::transport::Node transport;
  QTimer layoutTimer;
  int layoutAttempts=0;
  uint64_t lastState=0;
  std::mutex stateMutex;
  std::atomic<unsigned long> windowId{0};
  std::atomic<bool> captureDone{false},captureOK{false};
  std::atomic<int> wx{0},wy{0},ww{0},wh{0};
 public:
  DashWeatherGui() {
    QObject::connect(&layoutTimer,&QTimer::timeout,this,[this]{Layout();});
  }
  void LoadConfig(const tinyxml2::XMLElement*) override {
    QFile::remove("/tmp/dash_active_screen.json");
    auto main=gz::gui::App()->findChild<gz::gui::MainWindow*>();
    if (main) main->installEventFilter(this);
    transport.Subscribe("/environment/state",&DashWeatherGui::State,this);
    transport.Advertise("/environment/gui_status",&DashWeatherGui::Status,this);
    transport.Advertise("/environment/gui_capture",&DashWeatherGui::Capture,this);
    layoutTimer.start(250);
  }
  bool Status(const gz::msgs::StringMsg&,gz::msgs::StringMsg &reply) {
    reply.set_data("{\"mode\":"+std::to_string(renderer.applied.load())+",\"window\":["+
      std::to_string(wx)+","+std::to_string(wy)+","+std::to_string(ww)+","+std::to_string(wh)+"],\"window_id\":"+std::to_string(windowId.load())+"}");return true;
  }
  bool Capture(const gz::msgs::StringMsg&,gz::msgs::Boolean &reply) {
    captureDone=false;captureOK=false;
    QMetaObject::invokeMethod(this,[this] {
      auto main=gz::gui::App()->findChild<gz::gui::MainWindow*>();
      auto window=main ? main->QuickWindow() : nullptr;
      if (window) captureOK=window->grabWindow().save("/tmp/dash_gazebo_capture.png");
      captureDone=true;
    },Qt::QueuedConnection);
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while (!captureDone && std::chrono::steady_clock::now()<deadline) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    reply.set_data(captureDone && captureOK);return true;
  }
  void State(const gz::msgs::StringMsg &msg) {
    try {
      std::lock_guard<std::mutex> lock(stateMutex);
      auto state=std::stoull(msg.data());
      if (state>=lastState && (state&3)<=2) {lastState=state;renderer.requested=state&3;}
    } catch (const std::exception&) {}
  }
  bool eventFilter(QObject *object,QEvent *event) override {
    if (event->type()==gz::gui::events::Render::kType) renderer.Render();
    return QObject::eventFilter(object,event);
  }
  void Layout() {
    if (this->CardItem()) this->CardItem()->setVisible(false);
    auto main=gz::gui::App()->findChild<gz::gui::MainWindow*>();
    auto window=main ? main->QuickWindow() : nullptr;
    if (!window || !window->isVisible()) {if (++layoutAttempts>120) layoutTimer.stop();return;}
    auto screen=QGuiApplication::screenAt(QCursor::pos());
    if (!screen) screen=QGuiApplication::primaryScreen();
    auto area=screen->availableGeometry();
    QFile shared("/tmp/dash_active_screen.json");
    if (shared.open(QIODevice::ReadOnly)) {
      auto rect=QJsonDocument::fromJson(shared.readAll()).array();shared.close();
      if (rect.size()==4) area=QRect(rect[0].toInt(),rect[1].toInt(),rect[2].toInt(),rect[3].toInt());
    } else if (shared.open(QIODevice::WriteOnly)) {
      shared.write(QJsonDocument(QJsonArray{area.x(),area.y(),area.width(),area.height()}).toJson());shared.close();
    }
    auto margin=window->frameMargins();
    int half=area.width()/2;
    QRect target(area.x()+half+margin.left(),area.y()+margin.top(),
      area.width()-half-margin.left()-margin.right(),area.height()-margin.top()-margin.bottom());
    window->setWindowState(Qt::WindowNoState);window->setGeometry(target);
    windowId=window->winId();
    auto frame=window->frameGeometry();wx=frame.x();wy=frame.y();ww=frame.width();wh=frame.height();
    if (++layoutAttempts>=20) layoutTimer.stop();
  }
};
}
GZ_ADD_PLUGIN(dash::DashWeatherGui,gz::gui::Plugin)
#include "WeatherGui.moc"
