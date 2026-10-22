%% test_standalone_yakup.m  --  standalone verification of Yakup's modules
% Run from MATLAB (no Python / simulator needed):
%     >> cd matlab_pipeline
%     >> test_standalone_yakup
% Tests  yakup_low_level_enhance.m  and  yakup_poly_and_pid.m  on synthetic data,
% prints PASS/FAIL per check, shows a comparison figure, and raises an error if
% any check failed.
clear; clc; close all;
addpath(fileparts(mfilename('fullpath')));
rng(7);                                   % reproducible noise

H = 360; W = 640;                         % bird's-eye size used by the mock IPM
xm = (3.7/700)*(1280/W);                  % m/px (same rescaling as the module)
laneW_px = 3.7/xm;                        % 350 px
xb = W/2 + 20;                            % centre line 20 px right of the car
off_true = 20*xm;                         % expected lateral offset [m]
R = struct('pass', 0, 'fail', 0);

%% ------------------------------------------------------------------------
%  PART 1 : yakup_low_level_enhance  (day / night / fog)
%  ------------------------------------------------------------------------
fprintf('\n=== PART 1: low-level enhancement ===\n');
curveA = struct('a1', 1e-3, 'b1', -0.15);
base   = make_road(H, W, xb, curveA, laneW_px);          % clear daytime frame

frames.day   = base;
frames.night = im2uint8(im2double(base) * 0.18);          % darkened
t = 0.35; airlight = 0.85;                                % fog: I=J*t+A(1-t)
frames.fog   = im2uint8(im2double(base)*t + airlight*(1-t));

conds = {'day', 'night', 'fog'};
enhanced = struct();
for i = 1:numel(conds)
    c = conds{i};
    in = frames.(c);
    [out, diag, info] = yakup_low_level_enhance(in);
    enhanced.(c) = out;

    R = check(R, sprintf('[%s] condition identified as "%s" (V_mean=%.0f)', ...
                         c, diag, info.V_mean), strcmp(diag, c));
    R = check(R, sprintf('[%s] output non-empty uint8 RGB, same size', c), ...
        ~isempty(out) && isa(out, 'uint8') && isequal(size(out), size(in)) && ndims(out)==3);
    R = check(R, sprintf('[%s] no NaN / no clipping artifacts', c), ...
        ~any(isnan(double(out(:)))) && sat_frac(out) <= sat_frac(in) + 0.05 ...
        && mean(all(out == 0, 3), 'all') < 0.05);
    if ~strcmp(c, 'day')                                  % contrast must improve
        R = check(R, sprintf('[%s] contrast improved (std %.1f -> %.1f)', c, ...
            std(double(rgb2gray(in)), 0, 'all'), std(double(rgb2gray(out)), 0, 'all')), ...
            std(double(rgb2gray(out)), 0, 'all') > std(double(rgb2gray(in)), 0, 'all'));
    end
end
R = check(R, '[night] brightness lifted by CLAHE', ...
    mean(enhanced.night, 'all') > mean(frames.night, 'all'));

%% ------------------------------------------------------------------------
%  PART 2 : yakup_poly_and_pid
%  ------------------------------------------------------------------------
fprintf('\n=== PART 2: polynomial fit, smoothing, dropout, PID ===\n');
opts = struct('img_size', [H W], 'speed', 18, 'target_speed', 20);
dt = 0.1;  noise = 2;                                      % px

% ---- 2a. gentle curve, 10 iterations, left lane dropped at k = 6..8 -------
reset_pid_state();
yA = (100:3:H).';
xlT = polyval_curve(yA, H, xb, curveA, -laneW_px/2);       % noiseless truth
xl_true_bottom = polyval(polyfit(yA, xlT, 2), H);
steer = zeros(10,1); thr = steer; offs = steer; Rr = steer;
avgErr = nan(10,1); singleErr = nan(10,1); nL = steer;
for k = 1:10
    [lx, ly, rx, ry] = make_pts(yA, H, xb, curveA, laneW_px, noise);
    singleErr(k) = abs(polyval(polyfit(ly, lx, 2), H) - xl_true_bottom);
    if k >= 6 && k <= 8, lx = []; ly = []; end             % single-lane dropout
    [steer(k), thr(k), Rr(k), offs(k), co, inf_k] = ...
        yakup_poly_and_pid(lx, ly, rx, ry, dt, opts);
    avgErr(k) = abs(polyval(co(1,:), H) - xl_true_bottom);
    nL(k) = inf_k.n_left;
    if k == 5, coAt5 = co; offAt5 = offs(k); end
end
R = check(R, sprintf('5-frame average converges (avg err %.2f px <= worst single %.2f px, < 3 px)', ...
    avgErr(5), max(singleErr(1:5))), avgErr(5) <= max(singleErr(1:5)) && avgErr(5) < 3);
R = check(R, sprintf('lateral offset ~ truth (%.3f vs %.3f m)', offAt5, off_true), ...
    abs(offAt5 - off_true) < 0.10);
R = check(R, 'dropout k=6..8: left coefficients held from memory (finite)', ...
    all(isfinite(co(:))) && all(nL(6:8) == 5));
R = check(R, sprintf('dropout k=6..8: offset stays within 0.15 m (max dev %.3f m)', ...
    max(abs(offs(6:8) - offAt5))), all(abs(offs(6:8) - offAt5) < 0.15));
R = check(R, 'recovery k=9..10: both lanes fitted again, offset OK', ...
    all(abs(offs(9:10) - off_true) < 0.15));
R = check(R, sprintf('steering within [-1,1] (min %.3f, max %.3f)', min(steer), max(steer)), ...
    all(steer >= -1 & steer <= 1));
R = check(R, sprintf('throttle within [0,1] (min %.3f, max %.3f)', min(thr), max(thr)), ...
    all(thr >= 0 & thr <= 1));
R = check(R, 'radius of curvature positive & finite', all(Rr > 0 & isfinite(Rr)));

% ---- 2b. true inference: right lane only from the very first frame --------
reset_pid_state();
for k = 1:6
    [~, ~, rx, ry] = make_pts(yA, H, xb, curveA, laneW_px, noise);
    [s, th, ~, off_r, co_r] = yakup_poly_and_pid([], [], rx, ry, dt, opts);
end
R = check(R, 'single-lane: left never seen (coeffs NaN) ...', all(isnan(co_r(1,:))));
R = check(R, sprintf('... yet offset inferred from right lane (%.3f vs %.3f m)', off_r, off_true), ...
    isfinite(off_r) && abs(off_r - off_true) < 0.10 && abs(s) <= 1 && th >= 0 && th <= 1);

% ---- 2c. speed gain scheduling -------------------------------------------
yC = (200:3:H).';
sharp = struct('a1', 3.5e-3, 'b1', -0.15);                 % R ~ 95 m
reset_pid_state();
for k = 1:40
    [lx, ly, rx, ry] = make_pts(yC, H, xb, sharp, laneW_px, 1);
    [~, ~, Rs, ~, ~, inf_s] = yakup_poly_and_pid(lx, ly, rx, ry, dt, opts);
end
R = check(R, sprintf('sharp turn: R=%.0f m < 200, target speed %.1f mph in [12,15]', ...
    Rs, inf_s.target_speed), Rs < 200 && inf_s.target_speed >= 12 && inf_s.target_speed <= 15);

straight = struct('a1', 0, 'b1', 0);
reset_pid_state();
for k = 1:40
    [lx, ly, rx, ry] = make_pts(yA, H, xb, straight, laneW_px, 1);
    [~, ~, Rst, ~, ~, inf_t] = yakup_poly_and_pid(lx, ly, rx, ry, dt, opts);
end
R = check(R, sprintf('straight: R=%.0f m >= 200, target speed %.1f mph = 20', ...
    Rst, inf_t.target_speed), Rst >= 200 && abs(inf_t.target_speed - 20) < 0.05);

% ---- 2d. reset really clears state ----------------------------------------
reset_pid_state();
[~, ~, ~, ~, co0] = yakup_poly_and_pid([], [], [], [], dt, opts);
R = check(R, 'reset_pid_state() clears smoothing memory', all(isnan(co0(:))));

%% ------------------------------------------------------------------------
%  FIGURE : raw vs enhanced vs fitted polynomial
%  ------------------------------------------------------------------------
figure('Name', 'Yakup standalone test', 'Color', 'w', 'Position', [60 60 1200 800]);
yPlot = (100:H).';
for i = 1:numel(conds)
    c = conds{i};
    reset_pid_state();
    for k = 1:5                                           % fill the 5-frame memory
        [lx, ly, rx, ry] = make_pts(yA, H, xb, curveA, laneW_px, noise);
        [~, ~, ~, ~, co] = yakup_poly_and_pid(lx, ly, rx, ry, dt, opts);
    end
    subplot(3,3,(i-1)*3+1); imshow(frames.(c));   title(sprintf('Raw (%s)', c));
    subplot(3,3,(i-1)*3+2); imshow(enhanced.(c)); title(sprintf('Enhanced (%s)', c));
    subplot(3,3,(i-1)*3+3); imshow(enhanced.(c)); hold on;
    plot(polyval(co(1,:), yPlot), yPlot, 'g-', 'LineWidth', 2);
    plot(polyval(co(2,:), yPlot), yPlot, 'r-', 'LineWidth', 2);
    plot(polyval(mean(co,1), yPlot), yPlot, 'c--', 'LineWidth', 1.5);
    title('Fitted polynomials (L green, R red, centre cyan)');
end
reset_pid_state();

%% ------------------------------------------------------------------------
fprintf('\n=== SUMMARY: %d passed, %d failed ===\n', R.pass, R.fail);
if R.fail > 0, error('test_standalone_yakup:failed', '%d check(s) failed', R.fail); end

%% ========================= local helper functions =========================
function R = check(R, name, ok)
    if ok, R.pass = R.pass + 1; tag = 'PASS'; else, R.fail = R.fail + 1; tag = 'FAIL'; end
    fprintf('  [%s] %s\n', tag, name);
end

function f = sat_frac(img)        % fraction of pixels fully at 0 or 255 (all channels)
    f = mean(all(img == 0 | img == 255, 3), 'all');
end

function x = polyval_curve(y, H, xb, cv, shift)
    u = y - H;  x = xb + cv.b1*u + cv.a1*u.^2 + shift;
end

function [lx, ly, rx, ry] = make_pts(y, H, xb, cv, laneW, noise)
    ly = y; ry = y;
    lx = polyval_curve(y, H, xb, cv, -laneW/2) + noise*randn(size(y));
    rx = polyval_curve(y, H, xb, cv, +laneW/2) + noise*randn(size(y));
end

function img = make_road(H, W, xb, cv, laneW)
% Grey textured asphalt + two white 5 px lane lines following the curve.
    g = 0.30 + 0.02*randn(H, W);
    img = repmat(g, [1 1 3]);
    y = (1:H).';
    for s = [-1 1]
        xc = round(polyval_curve(y, H, xb, cv, s*laneW/2));
        for dx = -2:2
            col = min(max(xc + dx, 1), W);
            img(sub2ind([H W 3], y, col, ones(H,1)))   = 1;
            img(sub2ind([H W 3], y, col, 2*ones(H,1))) = 1;
            img(sub2ind([H W 3], y, col, 3*ones(H,1))) = 1;
        end
    end
    img = im2uint8(min(max(img, 0), 1));
end
