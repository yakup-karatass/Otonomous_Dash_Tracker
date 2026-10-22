function reset_pid_state()
%RESET_PID_STATE  Clear all persistent memory of yakup_poly_and_pid
%   (5-frame coefficient buffers, PID integral/derivative, low-pass filters,
%   cruise-control integrator, target-speed schedule).
%   Call on every simulator (re)start; drive_bridge.py does it on `connect`.
    yakup_poly_and_pid('reset');
end
