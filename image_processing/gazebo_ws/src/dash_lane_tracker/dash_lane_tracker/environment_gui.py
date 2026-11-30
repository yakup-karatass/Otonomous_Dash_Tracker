"""Qt HUD and asynchronous, pause-first Gazebo environment controls."""
import ast
import ctypes
from ament_index_python.packages import get_package_prefix
import json
import os
import re
import threading
import time
from pathlib import Path

import cv2
from PyQt5 import QtCore, QtGui, QtWidgets
from geometry_msgs.msg import Twist


_client = None
_client_lock = threading.Lock()


def gz_request(service, request_type, response_type, payload):
    global _client
    with _client_lock:
        if _client is None:
            library=Path(get_package_prefix('dash_environment'))/'lib/libDashWeatherClient.so'
            _client=ctypes.CDLL(str(library))
            _client.dash_weather_request.argtypes=[ctypes.c_char_p]*4+[ctypes.c_void_p,ctypes.c_size_t]
            _client.dash_weather_request.restype=ctypes.c_int
    output=ctypes.create_string_buffer(16384)
    attempts=3 if service in ('/environment/status','/environment/gui_status') else 1
    for attempt in range(attempts):
        result=_client.dash_weather_request(service.encode(),request_type.encode(),response_type.encode(),
                                             payload.encode(),output,len(output))
        text=output.value.decode()
        if result==1:
            return text
        if attempt+1<attempts:
            time.sleep(.2)
    raise RuntimeError(text)


def environment_status():
    response = gz_request('/environment/status', 'gz.msgs.StringMsg', 'gz.msgs.StringMsg', 'data: ""')
    match = re.search(r'data:\s*("(?:[^"\\]|\\.)*")', response)
    if not match:
        raise RuntimeError('Environment renderer is not ready')
    return json.loads(ast.literal_eval(match.group(1)))


class ScenarioWindow(QtWidgets.QWidget):
    result = QtCore.pyqtSignal(object, str)

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.busy = False
        self.worker = None
        self.closing = False
        self.pending_mode = None
        self.operation_id = 0
        self.last_action = None
        self.capture_pending = False
        self.capture_on_action = os.environ.get("DASH_GUI_CAPTURE") == "1"
        self.frame = None
        self.setWindowTitle('Oval scenario — Camera / BEV / Enhancement')
        self.setObjectName('scenarioWindow')
        self.setStyleSheet('QWidget { background: #151a22; color: #e7edf5; } QPushButton { padding: 8px; border: 1px solid #657087; border-radius: 4px; } QPushButton:checked { background: #375978; } QPushButton:disabled { color: #77808e; }')
        layout = QtWidgets.QVBoxLayout(self)
        self.image = QtWidgets.QLabel('Waiting for camera…')
        self.image.setAlignment(QtCore.Qt.AlignCenter)
        self.image.setMinimumSize(1, 1)
        self.image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        layout.addWidget(self.image, 1)
        controls = QtWidgets.QHBoxLayout()
        self.buttons = {}
        for key, title in [('fog', 'Sisli · Foggy'), ('night', 'Akşam · Night'),
                           ('day', 'Reset weather'), ('play', 'Pause / Resume')]:
            button = QtWidgets.QPushButton(title)
            button.setObjectName(key+'Button')
            if key in ('fog', 'night'):
                button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, mode=key: self.change(mode))
            self.buttons[key] = button
            controls.addWidget(button)
        layout.addLayout(controls)
        self.status = QtWidgets.QLabel('Waiting for environment renderer…')
        layout.addWidget(self.status)
        self.result.connect(self.completed)
        self.poll = QtCore.QTimer(self)
        self.poll.timeout.connect(lambda: self.change('status'))
        self.poll.start(1500)
        self.layout_attempts = 0
        self.layout_timer = QtCore.QTimer(self)
        self.layout_timer.timeout.connect(self.place_left)
        self.layout_timer.start(250)
        self.show()

    def place_left(self):
        if not self.isVisible():
            return
        screen = QtWidgets.QApplication.screenAt(QtGui.QCursor.pos()) or QtWidgets.QApplication.primaryScreen()
        area = screen.availableGeometry()
        shared=Path('/tmp/dash_active_screen.json')
        try:
            rectangle=json.loads(shared.read_text())
            area=QtCore.QRect(*rectangle)
        except (OSError,ValueError,TypeError):
            shared.write_text(json.dumps([area.x(),area.y(),area.width(),area.height()]))
        margins = self.windowHandle().frameMargins()
        self.setGeometry(area.x()+margins.left(), area.y()+margins.top(),
                         area.width()//2-margins.left()-margins.right(),
                         area.height()-margins.top()-margins.bottom())
        frame=self.frameGeometry()
        Path('/tmp/dash_hud_layout.json').write_text(json.dumps({
            'window':[frame.x(),frame.y(),frame.width(),frame.height()],
            'screen':[area.x(),area.y(),area.width(),area.height()],
            'window_id':int(self.winId()),
            'buttons':{name:[button.x(),button.y(),button.width(),button.height()] for name,button in self.buttons.items()}}))
        self.layout_attempts += 1
        if self.layout_attempts >= 20:
            self.layout_timer.stop()

    def set_frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.frame = QtGui.QPixmap.fromImage(QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                                                          rgb.strides[0], QtGui.QImage.Format_RGB888).copy())
        self.draw_frame()

    def draw_frame(self):
        if self.frame is not None:
            self.image.setPixmap(self.frame.scaled(self.image.size(), QtCore.Qt.KeepAspectRatio,
                                                   QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self.draw_frame()
        super().resizeEvent(event)

    def change(self, mode):
        if self.closing:
            return
        if self.busy:
            if mode != 'status':
                self.pending_mode = mode
            return
        self.busy = True
        self.capture_pending = mode != 'status'
        if mode != 'status':
            self.operation_id += 1
            self.last_action = mode
            for button in self.buttons.values():
                button.setEnabled(False)
            self.status.setText('Pausing and applying environment…' if mode != 'play' else 'Updating pause state…')
        def work():
            try:
                if mode == 'play':
                    paused = environment_status()['paused']
                    response = gz_request('/world/oval_course/control', 'gz.msgs.WorldControl', 'gz.msgs.Boolean',
                                          'pause: '+('false' if paused else 'true'))
                    if not re.search(r'data:\s*true', response):
                        raise RuntimeError('Pause/resume was not acknowledged')
                elif mode != 'status':
                    environment_status()  # establish discovery before a non-idempotent toggle
                    response = gz_request('/environment/set_mode', 'gz.msgs.StringMsg', 'gz.msgs.Boolean',
                                          'data: '+json.dumps(mode))
                    if not re.search(r'data:\s*true', response):
                        raise RuntimeError('Weather change was not acknowledged; check renderer logs')
                status=environment_status()
                if mode == 'play':
                    deadline = time.monotonic() + 5
                    while status['paused'] == paused and time.monotonic() < deadline:
                        time.sleep(.05)
                        status = environment_status()
                    if status['paused'] == paused:
                        raise RuntimeError('Gazebo did not apply the requested pause state')
                if not self.closing:
                    self.result.emit(status, '')
            except Exception as exc:
                if not self.closing:
                    self.result.emit(None, str(exc))
        self.worker=threading.Thread(target=work, daemon=True)
        self.worker.start()

    def completed(self, state, error):
        self.busy = False
        for button in self.buttons.values():
            button.setEnabled(True)
        if error:
            self.status.setText(error)
        else:
            self.node.environment_paused = state['paused']
            names = {0:'Day', 1:'Sisli / Foggy', 2:'Akşam / Night — headlights on'}
            self.buttons['fog'].setChecked(state['mode']==1)
            self.buttons['night'].setChecked(state['mode']==2)
            self.status.setText(names.get(state['mode'], 'Preparing renderer')+' — '+('Paused; resume to refresh camera' if state['paused'] else 'Running'))
        diagnostic=dict(state or {})
        diagnostic.update(operation_id=self.operation_id,last_action=self.last_action,busy=False,error=error)
        Path('/tmp/dash_ui_state.json').write_text(json.dumps(diagnostic))
        if self.capture_on_action and self.capture_pending:
            QtCore.QTimer.singleShot(100,lambda:self.grab().save('/tmp/dash_hud_capture.png'))
        self.capture_pending = False
        if self.pending_mode is not None:
            pending=self.pending_mode
            self.pending_mode=None
            QtCore.QTimer.singleShot(0,lambda:self.change(pending))

    def shutdown(self):
        self.closing=True
        self.poll.stop()
        self.layout_timer.stop()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=20)

    def closeEvent(self, event):
        if self.node.context.ok():
            self.node.cmd.publish(Twist())
        super().closeEvent(event)
