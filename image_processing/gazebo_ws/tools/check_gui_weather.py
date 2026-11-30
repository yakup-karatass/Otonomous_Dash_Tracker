#!/usr/bin/env python3
"""Exercise real X11 Qt buttons and check both renderers and window bounds."""
import argparse
import ctypes as c
import ctypes.util
import json
from pathlib import Path
import sys
import time

import shutil
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/dash_lane_tracker'))
from dash_lane_tracker.environment_gui import gz_request,environment_status
import ast,re


class ButtonEvent(c.Structure):
    _fields_=[('type',c.c_int),('serial',c.c_ulong),('send_event',c.c_int),('display',c.c_void_p),
              ('window',c.c_ulong),('root',c.c_ulong),('subwindow',c.c_ulong),('time',c.c_ulong),
              ('x',c.c_int),('y',c.c_int),('x_root',c.c_int),('y_root',c.c_int),
              ('state',c.c_uint),('button',c.c_uint),('same_screen',c.c_int)]
class Event(c.Union):
    _fields_=[('button',ButtonEvent),('padding',c.c_long*24)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='/workspace/reports/weather_gui')
    output=Path(parser.parse_args().output);output.mkdir(parents=True,exist_ok=True)
    x=c.CDLL(ctypes.util.find_library('X11'))
    x.XOpenDisplay.restype=c.c_void_p
    x.XDefaultRootWindow.argtypes=[c.c_void_p];x.XDefaultRootWindow.restype=c.c_ulong
    x.XSendEvent.argtypes=[c.c_void_p,c.c_ulong,c.c_int,c.c_long,c.POINTER(Event)]
    x.XFlush.argtypes=[c.c_void_p];x.XCloseDisplay.argtypes=[c.c_void_p]
    display=x.XOpenDisplay(None);assert display,'No X11 display'
    def gui_status():
        reply=gz_request('/environment/gui_status','gz.msgs.StringMsg','gz.msgs.StringMsg','data: ""')
        return json.loads(ast.literal_eval(re.search(r'data:\s*("(?:[^"\\]|\\.)*")',reply).group(1)))
    layout=json.loads(Path('/tmp/dash_hud_layout.json').read_text())
    gui=gui_status();sx,sy,sw,sh=layout['screen'];half=sw//2
    assert layout['window']==[sx,sy,half,sh],layout
    assert gui['window']==[sx+half,sy,sw-half,sh],gui
    def click(name):
        previous=json.loads(Path('/tmp/dash_ui_state.json').read_text()).get('operation_id',0)
        bx,by,bw,bh=layout['buttons'][name];px,py=bx+bw//2,by+bh//2
        for kind,mask,state in ((4,1<<2,0),(5,1<<3,1<<8)):
            event=Event();b=event.button;b.type=kind;b.display=display;b.window=layout['window_id']
            b.root=x.XDefaultRootWindow(display);b.time=int(time.monotonic()*1000)&0xffffffff
            b.x=px;b.y=py;b.x_root=sx+px;b.y_root=sy+py;b.state=state;b.button=1;b.same_screen=1
            assert x.XSendEvent(display,b.window,1,mask,c.byref(event))
            x.XFlush(display);time.sleep(.06)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            status=json.loads(Path('/tmp/dash_ui_state.json').read_text())
            if status.get('operation_id',0)>previous and status.get('last_action')==name:
                assert not status.get('error'),status
                return status
            time.sleep(.1)
        raise AssertionError('Qt did not complete '+name)
    def check(mode,paused):
        deadline=time.monotonic()+5
        status=environment_status()
        while (status['mode']!=mode or status['paused']!=paused) and time.monotonic()<deadline:
            time.sleep(.05)
            status=environment_status()
        assert status['mode']==mode and status['paused']==paused,status
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            gui=gui_status()
            if gui['mode']==mode:return status
            time.sleep(.1)
        raise AssertionError('GUI renderer did not apply mode')
    def capture(name):
        time.sleep(.3)
        reply=gz_request('/environment/gui_capture','gz.msgs.StringMsg','gz.msgs.Boolean','data: ""')
        assert 'data: true' in reply,reply
        shutil.copy('/tmp/dash_gazebo_capture.png',output/(name+'_gazebo.png'))
        shutil.copy('/tmp/dash_hud_capture.png',output/(name+'_hud.png'))
        for suffix in ('gazebo','hud'):
            pixels=cv2.imread(str(output/(name+'_'+suffix+'.png')))
            assert pixels is not None and pixels.std()>1,'Native capture is blank'
    results={'hud_layout':layout,'gazebo_layout':gui}
    # Start from day/running, then use the actual buttons rather than the mode service.
    if environment_status()['paused']:click('play')
    click('fog');anchor=check(1,True)
    click('night');night=check(2,True)
    assert night['position']==anchor['position'] and night['sim_time_ns']==anchor['sim_time_ns']
    click('night');check(0,True)
    click('fog');check(1,True)
    click('play');check(1,False);time.sleep(2);click('play');check(1,True);capture('fog')
    click('night');check(2,True)
    click('play');check(2,False);time.sleep(2);click('play');check(2,True);capture('night')
    click('day');check(0,True)
    click('play');check(0,False);capture('day')
    results['buttons']='fog, night, active-mode toggle, weather reset, pause/resume passed'
    results['paused_pose_invariant']=True
    (output/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2));x.XCloseDisplay(display)


if __name__=='__main__':main()
