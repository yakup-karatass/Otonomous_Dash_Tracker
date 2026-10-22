%% bench_pipeline.m  --  per-stage profiling of the MATLAB pipeline
% Usage (MATLAB):   >> cd matlab_pipeline;  >> bench_pipeline
% Builds 160x320 Udacity-sized frames (normal / night / fog, mimicking
% drive_bridge.apply_synthetic_weather) and reports the MEDIAN time of
%   * each pipeline stage
%   * yakup_low_level_enhance_baseline (Sprint 2)  vs  yakup_low_level_enhance
%   * the whole process_frame_pipeline call (flat-buffer entry point)
clear; clc;
addpath(fileparts(mfilename('fullpath')));
rng(3);  N = 40;

%% synthetic 160x320 driving frame: sky / grass / road with white+yellow lines
H = 160; W = 320;
img = zeros(H, W, 3);
img(1:60,:,:)   = repmat(reshape([0.55 0.70 0.90], 1,1,3), 60, W);        % sky
img(61:end,:,:) = repmat(reshape([0.25 0.40 0.15], 1,1,3), H-60, W);      % grass
for y = 61:H
    f = (y-60)/(H-60);  cx = 160;  half = 20 + 120*f;                     % road trapezoid
    xs = round(cx-half):round(cx+half);
    img(y, xs, :) = repmat(reshape([0.32 0.32 0.33], 1,1,3), 1, numel(xs));
    lw = max(1, round(3*f));
    for s = [-0.8 0.8]
        xl = round(cx + s*half); img(y, xl-lw:xl+lw, :) = 0.95;
    end
end
img = min(max(img + 0.02*randn(size(img)), 0), 1);
normal = im2uint8(img);
night  = im2uint8((im2double(normal).^2.2) * 0.35);
t = exp(-2.2*(1 - 0.75*linspace(0,1,H).')); t = repmat(t, [1 W 3]);
fog    = im2uint8(im2double(normal).*t + 0.82*(1-t));
frames = {normal, night, fog};  names = {'normal', 'night', 'fog'};

%% per-stage + enhance comparison
fprintf('\n%-8s | %-26s | %8s\n', 'mode', 'stage', 'ms');
fprintf('%s\n', repmat('-', 1, 48));
res = zeros(3, 6);
for i = 1:3
    fr = frames{i};
    [bev, tform] = mock_ipm_transform(fr);
    [enh, cond0, inf0] = yakup_low_level_enhance(bev);
    fprintf('%-8s | diagnosis: V_mean=%.0f V_std=%.1f dark=%.2f -> %s\n', ...
            names{i}, inf0.V_mean, inf0.V_std, inf0.dark_mean, cond0);
    [lx, ly, rx, ry] = mock_lane_extraction(enh);
    opts = struct('img_size', size(bev,[1 2]), 'speed', 15);

    tIpm  = med(@() mock_ipm_transform(fr), N);
    tOld  = med(@() yakup_low_level_enhance_baseline(bev), N);
    tNew  = med(@() yakup_low_level_enhance(bev), N);
    tLane = med(@() mock_lane_extraction(enh), N);
    tPoly = med(@() yakup_poly_and_pid(lx, ly, rx, ry, 0.05, opts), N);
    flat  = reshape(permute(fr, [3 2 1]), 1, []);
    tFull = med(@() process_frame_pipeline(flat, H, W, 3, 15, 0.05, false, false), N);
    res(i,:) = [tIpm tOld tNew tLane tPoly tFull];
    fprintf('%-8s | %-26s | %8.1f\n', names{i}, 'mock IPM (Mehmet)',        tIpm);
    fprintf('%-8s | %-26s | %8.1f\n', names{i}, 'enhance BEFORE (Sprint 2)', tOld);
    fprintf('%-8s | %-26s | %8.1f   (env=%s)\n', names{i}, 'enhance AFTER  (Sprint 3)', tNew, cond0);
    fprintf('%-8s | %-26s | %8.1f\n', names{i}, 'mock lanes (Mehmet)',      tLane);
    fprintf('%-8s | %-26s | %8.1f\n', names{i}, 'poly + PID (Yakup)',       tPoly);
    fprintf('%-8s | %-26s | %8.1f\n', names{i}, 'FULL process_frame_pipeline', tFull);
    fprintf('%s\n', repmat('-', 1, 48));
end
fprintf('\nSUMMARY (median ms)\n%-8s | %10s | %10s | %8s | %12s | %8s\n', ...
    'mode', 'enh before', 'enh after', 'speedup', 'full loop', 'FPS');
for i = 1:3
    fprintf('%-8s | %10.1f | %10.1f | %7.1fx | %12.1f | %8.1f\n', names{i}, ...
        res(i,2), res(i,3), res(i,2)/res(i,3), res(i,6), 1000/res(i,6));
end

function m = med(f, n)
    f(); f();                                % warm-up (JIT / caches)
    t = zeros(n,1);
    for k = 1:n, tic; f(); t(k) = toc*1000; end
    m = median(t);
end
