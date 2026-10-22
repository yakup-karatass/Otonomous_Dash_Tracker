function [steering_angle, throttle, radius_of_curvature, lateral_offset, poly_coeffs, info] = ...
        yakup_poly_and_pid(left_x, left_y, right_x, right_y, dt, opts)
%YAKUP_POLY_AND_PID  Polynomial lane fit, temporal smoothing, curvature,
%                    lateral offset, PID steering and cruise-control throttle.
%
%   [steer, thr, R, e, coeffs, info] = yakup_poly_and_pid(lx, ly, rx, ry, dt)
%   [...] = yakup_poly_and_pid(lx, ly, rx, ry, dt, opts)
%   yakup_poly_and_pid('reset')      % clear ALL persistent state
%                                    % (same as reset_pid_state())
%
%   Inputs (pixel coordinates in the bird's-eye image, y grows downward)
%     left_x,left_y,right_x,right_y : lane pixels (vectors, may be empty)
%     dt   : seconds since previous frame
%     opts : optional struct
%        .img_size     [H W] of the BEV image          (default [720 1280])
%        .speed        current vehicle speed (sim mph) (default NaN -> const throttle)
%        .target_speed straight-road cruise set point   (default 20)
%        .Kp .Ki .Kd   steering PID gains               (calibrated defaults in code)
%        .k_heading    heading-error weight [m/rad]
%        .tau_err      error low-pass time constant [s]
%        .tau_thr      throttle low-pass time constant [s]   (0.3)
%        .thr_slew     max throttle change [1/s]             (1.5)
%
%   Outputs
%     steering_angle      : [-1,1] (+ = right), simulator units. Soft-saturated
%                           (tanh) and slew-rate limited -> no hard clipping.
%     throttle            : [0,1]
%     radius_of_curvature : metres (centre line, capped at 1e4 = straight)
%     lateral_offset      : metres, + = lane centre is to the RIGHT of the car
%     poly_coeffs         : 2x3 smoothed [a b c] (row 1 left, row 2 right)
%                           x(y) = a*y^2 + b*y + c, NaN if never observed
%     info                : struct(target_speed, target_speed_raw, err_filt,
%                                  radius_filt, n_left, n_right)
%
%   Gain scheduling (speed): R >= 200 m -> 20 mph.  R < 200 m -> 15 mph at
%   200 m falling linearly to 12 mph at <= 80 m.  Curvature is low-passed and
%   the target speed is slew-limited (4 mph/s) to avoid throttle jerks.

    persistent bufL bufR cntL cntR integ prevErr first vInteg lastSteer ...
               eOffF eHdgF kF vTgtF thrPrev
    N_MEM = 5;  MIN_PTS = 15;

    % ---- explicit reset ----------------------------------------------------
    if nargin == 1 && ischar(left_x) && strcmpi(left_x, 'reset')
        first = [];                    % forces re-initialisation below
        bufL = []; bufR = []; cntL = 0; cntR = 0; integ = 0; prevErr = 0;
        vInteg = 0; lastSteer = 0; eOffF = []; eHdgF = []; kF = []; vTgtF = [];
        thrPrev = [];
        return
    end

    if isempty(first)
        bufL = zeros(3, N_MEM); bufR = zeros(3, N_MEM);
        cntL = 0; cntR = 0; integ = 0; prevErr = 0; first = true;
        vInteg = 0; lastSteer = 0; eOffF = []; eHdgF = []; kF = []; vTgtF = [];
        thrPrev = [];
    end

    % ---- options ----------------------------------------------------------
    if nargin < 6, opts = struct(); end
    H_W   = getopt(opts, 'img_size', [720 1280]);
    speed = getopt(opts, 'speed', NaN);
    vTgt  = getopt(opts, 'target_speed', 20);
    % ---- calibrated defaults (tune_pid_offline.m, Sprint 3) ---------------
    % Closed-loop kinematic model of Track 1 (straights + R=50 m left bend +
    % R=60 m right bend, 80 ms latency): rms lateral error 0.29 -> 0.13 m,
    % steering-rate rms 1.39 -> 0.2 /s vs the Sprint-2 gains (0.45/0.02/0.15,
    % kh 1.5, tau 0.12).  tau_err 0.10 (not the 0.05 grid optimum) keeps margin
    % against real BEV noise.  Kff stays 0: no measurable gain in the model.
    % Re-tune live: weaving -> lower Kp/Kd; cutting bends -> raise k_heading.
    Kp = getopt(opts, 'Kp', 0.70);  Ki = getopt(opts, 'Ki', 0.02);
    Kd = getopt(opts, 'Kd', 0.20);  kh = getopt(opts, 'k_heading', 0.5);
    tauE = getopt(opts, 'tau_err', 0.10);
    tauT = getopt(opts, 'tau_thr', 0.3);
    thrSlew = getopt(opts, 'thr_slew', 1.5);
    H = H_W(1);  W = H_W(2);
    dt = max(dt, 1e-3);

    % ---- pixel -> metre scales (spec: 30/720 and 3.7/700 for a 720x1280 BEV;
    %      rescaled automatically if the BEV has another resolution) --------
    ym = (30/720)  * (720/H);          % m / px (longitudinal)
    xm = (3.7/700) * (1280/W);         % m / px (lateral)
    laneW_px = 3.7 / xm;               % nominal lane width in pixels

    % ---- 1. second-order fits --------------------------------------------
    cL = fit_lane(left_x,  left_y,  MIN_PTS);
    cR = fit_lane(right_x, right_y, MIN_PTS);

    % plausibility: if both found, lane width at the bottom must be sane
    if ~isempty(cL) && ~isempty(cR)
        wBot = polyval(cR, H) - polyval(cL, H);
        if wBot < 0.5*laneW_px || wBot > 1.6*laneW_px
            cL = []; cR = [];          % treat as dropout -> use memory
        end
    end

    % ---- 2. temporal smoothing (moving average of last 5 valid fits) -----
    if ~isempty(cL), bufL = [cL(:), bufL(:,1:N_MEM-1)]; cntL = min(cntL+1, N_MEM); end
    if ~isempty(cR), bufR = [cR(:), bufR(:,1:N_MEM-1)]; cntR = min(cntR+1, N_MEM); end

    haveL = cntL > 0;  haveR = cntR > 0;
    if haveL, avgL = mean(bufL(:,1:cntL), 2).'; else, avgL = nan(1,3); end
    if haveR, avgR = mean(bufR(:,1:cntR), 2).'; else, avgR = nan(1,3); end
    poly_coeffs = [avgL; avgR];

    % ---- 3. use one boundary to infer the other if only one is known -----
    if ~haveL && ~haveR
        % nothing ever seen: hold last command, creep forward
        steering_angle = lastSteer; throttle = 0.1;
        radius_of_curvature = 1e4; lateral_offset = 0;
        info = make_info(vTgt, vTgt, 0, 1e4, cntL, cntR);
        return
    elseif ~haveL
        avgL = avgR - [0 0 laneW_px];
    elseif ~haveR
        avgR = avgL + [0 0 laneW_px];
    end
    cC = (avgL + avgR) / 2;                        % centre-line polynomial

    % ---- 4. curvature + lateral offset (metres) --------------------------
    yEval = H;                                      % evaluate at car (bottom)
    xCenterPx = polyval(cC, yEval);
    lateral_offset = (xCenterPx - W/2) * xm;        % camera at image centre

    A = cC(1)*xm/ym^2;  B = cC(2)*xm/ym;  yM = yEval*ym;
    if abs(A) < 1e-9
        radius_of_curvature = 1e4;
    else
        radius_of_curvature = min(1e4, (1 + (2*A*yM + B)^2)^1.5 / abs(2*A));
    end

    % ---- 5. PID steering on LOW-PASS FILTERED offset & heading -----------
    heading = -atan(2*cC(1)*yEval + cC(2));         % rad, + = lane bends right
    alpha = dt / (tauE + dt);                       % 1st-order IIR, dt-aware
    if isempty(eOffF), eOffF = lateral_offset; eHdgF = heading; end
    eOffF = eOffF + alpha*(lateral_offset - eOffF);
    eHdgF = eHdgF + alpha*(heading        - eHdgF);
    err = eOffF + kh*eHdgF;

    % derivative acts on the filtered error -> no derivative kick
    if first, deriv = 0; first = false; else, deriv = (err - prevErr)/dt; end
    prevErr = err;

    u = Kp*err + Ki*integ + Kd*deriv;
    if abs(u) < 0.9                                 % conditional anti-windup
        integ = max(-5, min(5, integ + err*dt));
        u = Kp*err + Ki*integ + Kd*deriv;
    end
    sNew = tanh(u);                                 % soft saturation, |s|<1
    dMax = 2.5 * dt;                                % slew limit (units/s)
    steering_angle = lastSteer + max(-dMax, min(dMax, sNew - lastSteer));
    steering_angle = max(-1, min(1, steering_angle));
    lastSteer = steering_angle;

    % ---- 6. cruise control with curvature-scheduled target speed ---------
    kappa = 1 / radius_of_curvature;                % low-pass curvature
    if isempty(kF), kF = kappa; end
    kF = kF + (dt/(0.5 + dt)) * (kappa - kF);
    Rf = 1 / max(kF, 1e-4);

    if Rf >= 200
        tgtRaw = vTgt;                              % straight: full speed
    else                                            % sharp turn: 12..15 mph
        tgtRaw = (12 + 3*max(0, min(1, (Rf - 80)/120))) * (vTgt/20);
    end
    if isempty(vTgtF), vTgtF = vTgt; end
    vTgtF = vTgtF + max(-4*dt, min(4*dt, tgtRaw - vTgtF));   % slew 4 mph/s

    if isnan(speed)
        throttle = 0.3;
    else
        vErr = vTgtF - speed;
        thrU = 0.10*vErr + 0.02*vInteg;
        if thrU > 0 && thrU < 1                     % anti-windup
            vInteg = max(-10, min(10, vInteg + vErr*dt));
        elseif thrU <= 0 && vInteg > 0
            vInteg = max(0, vInteg + vErr*dt);      % bleed integrator
        end
        thrCmd = max(0, min(1, 0.10*vErr + 0.02*vInteg));  % no braking
        % smooth the command: 1st-order low-pass + slew limit (no throttle jerk
        % when the target speed drops at a bend or recovers on the exit)
        if isempty(thrPrev), thrPrev = thrCmd; end
        stp = (dt/(tauT + dt)) * (thrCmd - thrPrev);
        thrPrev = thrPrev + max(-thrSlew*dt, min(thrSlew*dt, stp));
        throttle = max(0, min(1, thrPrev));
    end

    info = make_info(vTgtF, tgtRaw, err, Rf, cntL, cntR);
end

% ======================================================================
function info = make_info(tgt, tgtRaw, err, Rf, nL, nR)
    info = struct('target_speed', tgt, 'target_speed_raw', tgtRaw, ...
                  'err_filt', err, 'radius_filt', Rf, 'n_left', nL, 'n_right', nR);
end

function c = fit_lane(x, y, minPts)
% x(y) = a*y^2 + b*y + c ; [] when too few / degenerate points
    x = double(x(:)); y = double(y(:));
    if numel(x) < minPts || numel(x) ~= numel(y) || (max(y) - min(y)) < 20
        c = []; return
    end
    ws = warning('off', 'all');
    c = polyfit(y, x, 2);
    warning(ws);
    if any(~isfinite(c)), c = []; end
end

function v = getopt(s, name, default)
    if isfield(s, name) && ~isempty(s.(name)), v = s.(name); else, v = default; end
end
