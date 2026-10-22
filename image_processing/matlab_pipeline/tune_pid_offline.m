%% tune_pid_offline.m  --  closed-loop calibration of the steering controller
% Usage:   >> cd matlab_pipeline;  >> tune_pid_offline
%
% WHAT THIS IS: a kinematic-bicycle closed loop around the REAL
% yakup_poly_and_pid.m.  A vehicle drives a Track-1-like road (straights, a
% long LEFT bend like the lake curve, then a RIGHT bend).  At every control
% step the true lane boundaries are projected into the bird's-eye pixel grid
% (360x640, ym = 30/360 m/px, xm = 3.7/350 m/px, visible 2.5..14 m ahead,
% 1 px noise) and fed to the controller; its steering/throttle drive the model.
% WHAT IT IS NOT: the Udacity simulator.  Vehicle constants below are
% estimates, so treat the result as a calibrated STARTING POINT and confirm /
% fine-tune live (see the checklist).  Edit CAR to match what you observe.
clear; clc; close all;
addpath(fileparts(mfilename('fullpath')));
rng(11);

CAR.L        = 2.5;            % wheelbase [m]               (estimate)
CAR.maxSteer = deg2rad(25);    % steering command 1.0 = 25 deg (Udacity convention)
CAR.tauSteer = 0.15;           % steering actuator lag [s]   (estimate)
CAR.accel    = 4.0;            % m/s^2 per unit throttle     (estimate)
CAR.drag     = 0.10;           % 1/s linear drag             (estimate)

CFG.dt      = 0.05;            % control period  (20 FPS)
CFG.latency = 0.08;            % extra processing + network delay [s]
CFG.v0_mph  = 12;              % initial speed
CFG.e0      = 0.5;             % initial lateral error [m] (right of centre)
CFG.psi0    = deg2rad(3);      % initial heading error

road = build_road([ 60  0;      % straight 60 m
                    78.5  deg2rad(-90); % LEFT  bend R=50 m (lake-curve-like): L = R*pi/2
                    40  0;
                    94.2  deg2rad(+90); % RIGHT bend R=60 m
                    30  0]);

%% ---- reference: current defaults ---------------------------------------
base = struct();                                  % empty -> controller defaults
mB = simulate(base, CAR, CFG, road);
fprintf('\nCURRENT DEFAULTS : %s\n', fmt(mB));

%% ---- grid search --------------------------------------------------------
Kp  = [0.5 0.7 0.9];
Kd  = [0.1 0.2 0.3 0.4];
kh  = [0 0.25 0.5 1];
tau = [0.03 0.05 0.10];
Kff = [0 8];
[G1,G2,G3,G4,G5] = ndgrid(Kp, Kd, kh, tau, Kff);
n = numel(G1);  cost = inf(n,1);  M = cell(n,1);
fprintf('Searching %d gain sets ...\n', n);
for i = 1:n
    p = struct('Kp',G1(i),'Kd',G2(i),'k_heading',G3(i),'tau_err',G4(i),'Kff',G5(i));
    M{i} = simulate(p, CAR, CFG, road);
    cost(i) = M{i}.cost;
end
[~, idx] = sort(cost);
fprintf('\nTOP 6 (cost = rmsE + 2*maxE + 0.5*steerRate + 0.3*thrRate + 100*fail)\n');
for r = 1:6
    i = idx(r);
    fprintf(' %d) Kp=%.2f Kd=%.2f kh=%.1f tau=%.2f Kff=%g | %s\n', r, G1(i), G2(i), G3(i), G4(i), G5(i), fmt(M{i}));
end
b = idx(1);
best = struct('Kp',G1(b),'Kd',G2(b),'k_heading',G3(b),'tau_err',G4(b),'Kff',G5(b));

%% ---- robustness of the best set ----------------------------------------
fprintf('\nROBUSTNESS of best set (Ki = 0.02):\n');
tests = { 'nominal 20 FPS, 80 ms delay',  CFG;
          '10 FPS (dt 0.1)',               setf(CFG,'dt',0.10);
          '150 ms delay',                  setf(CFG,'latency',0.15);
          'start 1.0 m off-centre',        setf(CFG,'e0',1.0);
          'v0 = 18 mph',                   setf(CFG,'v0_mph',18) };
for k = 1:size(tests,1)
    fprintf('  %-30s %s\n', tests{k,1}, fmt(simulate(best, CAR, tests{k,2}, road)));
end

%% ---- plot best vs defaults ---------------------------------------------
[~, tr1] = simulate(base, CAR, CFG, road);
[~, tr2] = simulate(best, CAR, CFG, road);
figure('Color','w','Position',[80 80 1100 750]);
subplot(2,2,1); plot(tr1.s, tr1.e, 'r', tr2.s, tr2.e, 'b', 'LineWidth', 1.3); grid on
title('Lateral error vs distance'); xlabel('m'); ylabel('m'); legend('defaults','tuned');
subplot(2,2,2); plot(tr1.s, tr1.steer, 'r', tr2.s, tr2.steer, 'b', 'LineWidth', 1.3); grid on
title('Steering command'); xlabel('m');
subplot(2,2,3); plot(tr1.s, tr1.v, 'r', tr2.s, tr2.v, 'b', 'LineWidth', 1.3); grid on
title('Speed [mph]'); xlabel('m');
subplot(2,2,4); plot(tr1.s, tr1.thr, 'r', tr2.s, tr2.thr, 'b', 'LineWidth', 1.3); grid on
title('Throttle'); xlabel('m');
saveas(gcf, fullfile(fileparts(mfilename('fullpath')), 'tune_result.png'));

fprintf('\nRECOMMENDED opts (paste as defaults in yakup_poly_and_pid.m):\n');
fprintf('  Kp=%.2f  Ki=0.02  Kd=%.2f  k_heading=%.1f  tau_err=%.2f  Kff=%g\n', ...
    best.Kp, best.Kd, best.k_heading, best.tau_err, best.Kff);

%% ========================= local functions ===============================
function s = fmt(m)
    s = sprintf('rmsE %.2fm maxE %.2fm | steerRate %.2f/s | thrRate %.2f/s | v %.1f-%.1f mph | %s', ...
        m.rmsE, m.maxE, m.steerRate, m.thrRate, m.vmin, m.vmax, ternary(m.fail, 'FAILED', 'ok'));
end
function r = ternary(c, a, b), if c, r = a; else, r = b; end, end
function c = setf(c, f, v), c.(f) = v; end

function road = build_road(segs)
% segs rows: [length_m  total_heading_change_rad] (+ = right turn). Sampled 0.25 m.
    ds = 0.25; X = 0; Y = 0; psi = 0; P = [X Y psi];
    for k = 1:size(segs,1)
        Ls = segs(k,1); dpsi = segs(k,2);
        n = round(Ls/ds);
        for j = 1:n
            psi = psi + dpsi/n;                       % curvature spread over segment
            X = X + ds*sin(psi); Y = Y + ds*cos(psi);
            P(end+1,:) = [X Y psi]; %#ok<AGROW>
        end
    end
    rv = [cos(P(:,3)) -sin(P(:,3))];                  % right-hand unit vectors
    road.c = P(:,1:2); road.psi = P(:,3); road.rv = rv; road.ds = ds;
    road.R = P(:,1:2) + 1.85*rv;  road.Lb = P(:,1:2) - 1.85*rv;
end

function [m, tr] = simulate(p, CAR, CFG, road)
    H = 360; W = 640; ym = 30/H; xm = 3.7/350; % BEV scale (matches module rescaling)
    dt = CFG.dt; mph = 0.44704;
    reset_pid_state();
    X = road.c(1,1) + CFG.e0; Y = road.c(1,2); psi = CFG.psi0;
    v = CFG.v0_mph*mph; del = 0; thr = 0.2; steer = 0;
    nd = max(0, round(CFG.latency/dt)); q = zeros(1, nd);  % command delay line
    totalLen = size(road.c,1)*0.5; Nmax = ceil(120/dt);
    S=zeros(Nmax,1); E=S; ST=S; V=S; TH=S; k = 0; fail = false;
    opts = struct('img_size',[H W],'speed',v/mph,'target_speed',20);
    names = fieldnames(p); for f = 1:numel(names), opts.(names{f}) = p.(names{f}); end

    for step = 1:Nmax
        fwd = [sin(psi) cos(psi)]; rgt = [cos(psi) -sin(psi)];
        % ---- perceive: project lane boundaries into the BEV grid ----
        [lx,ly] = project(road.Lb, [X Y], fwd, rgt, H, W, ym, xm);
        [rx,ry] = project(road.R,  [X Y], fwd, rgt, H, W, ym, xm);
        opts.speed = v/mph;
        [s_cmd, t_cmd] = yakup_poly_and_pid(lx, ly, rx, ry, dt, opts);
        % ---- actuation with processing latency ----
        if nd > 0, q = [s_cmd q(1:end-1)]; steer = q(end); else, steer = s_cmd; end
        thr = t_cmd;
        del = del + dt/CAR.tauSteer*(steer*CAR.maxSteer - del);
        psi = psi + v/CAR.L*tan(del)*dt;
        X = X + v*sin(psi)*dt; Y = Y + v*cos(psi)*dt;
        v = max(0, v + (CAR.accel*thr - CAR.drag*v)*dt);
        % ---- truth ----
        d2 = (road.c(:,1)-X).^2 + (road.c(:,2)-Y).^2; [~, j] = min(d2);
        e = ([X Y] - road.c(j,:)) * road.rv(j,:).';     % + = right of centre
        k = k + 1; S(k) = (j-1)*road.ds; E(k) = e; ST(k) = s_cmd; V(k) = v/mph; TH(k) = t_cmd;
        if abs(e) > 1.85, fail = true; break; end         % left own lane
        if j >= size(road.c,1)-2, break; end
    end
    S=S(1:k); E=E(1:k); ST=ST(1:k); V=V(1:k); TH=TH(1:k);
    m.rmsE = sqrt(mean(E.^2)); m.maxE = max(abs(E));
    m.steerRate = sqrt(mean((diff(ST)/dt).^2)); m.thrRate = sqrt(mean((diff(TH)/dt).^2));
    m.vmin = min(V); m.vmax = max(V); m.fail = fail || j < size(road.c,1)-2;
    m.cost = m.rmsE + 2*m.maxE + 0.5*m.steerRate + 0.3*m.thrRate + 100*m.fail;
    tr = struct('s',S,'e',E,'steer',ST,'v',V,'thr',TH);
end

function [px, py] = project(B, pos, fwd, rgt, H, W, ym, xm)
% boundary polyline (world) -> BEV pixels; visible 2.5..14 m ahead, inside image
    rel = B - pos;  f = rel*fwd.';  l = rel*rgt.';
    ok = f > 2.5 & f < 14;
    row = H - f(ok)/ym;  col = W/2 + l(ok)/xm;
    in = col >= 1 & col <= W;
    row = row(in); col = col(in);
    px = col + 1.0*randn(size(col)); py = row;
end
