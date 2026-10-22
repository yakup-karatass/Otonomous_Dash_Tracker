function [steering_angle, throttle, radius, offset, condition, loop_ms, target_speed] = ...
        process_frame_pipeline(frame, H, W, C, speed, dt, show_debug, verbose)
%PROCESS_FRAME_PIPELINE  Main orchestrator, called from Python per frame.
%   [steer, thr, R, e, cond, ms] = process_frame_pipeline(flat, H, W, C, speed, dt)
%
%   frame : EITHER a flat 1xN uint8 buffer in C (row-major) order, as sent by
%           drive_bridge.py, with N = H*W*C   (fast path)
%           OR an ordinary HxWx3 uint8 image (H, W, C are then ignored).
%   H,W,C : image dimensions (rows, columns, channels)
%   speed : vehicle speed (sim mph)    dt : seconds since last frame
%   show_debug (optional, default false) : live window with HUD overlay
%   verbose    (optional, default true)  : print timing line to the Command Window
%   loop_ms : execution time of this call in milliseconds (also printed)
%   target_speed : scheduled cruise target [mph] (curvature gain scheduling)
%
%   Stage owners:  [Y]akup  /  [M]ehmet (currently mock_* placeholders)
%     0 [Y] reshape flat buffer -> RGB image
%     1 [M] mock_ipm_transform      frame -> bird's-eye view
%     2 [Y] yakup_low_level_enhance diagnose day/night/fog, CLAHE/dehaze
%     3 [M] mock_lane_extraction    enhanced BEV -> lane pixels, lane type
%     4 [Y] yakup_poly_and_pid      fit, smooth, curvature, PID, throttle
%     5 [M] mock_hud_overlay        corridor + HUD (debug only)

    t0 = tic;
    if nargin < 7 || isempty(show_debug), show_debug = false; end
    if nargin < 8 || isempty(verbose),    verbose    = true;  end

    % 0. [YAKUP] rebuild the image. The buffer is row-major (NumPy), MATLAB is
    %    column-major, so: reshape to [C W H] then permute to [H W C].
    if isvector(frame)
        frame = permute(reshape(uint8(frame), [round(C) round(W) round(H)]), [3 2 1]);
    else
        frame = uint8(frame);
    end

    % 1. [MEHMET] bird's-eye view
    [bev, tform] = mock_ipm_transform(frame);

    % 2. [YAKUP] lighting diagnosis + enhancement
    [enh, condition] = yakup_low_level_enhance(bev);

    % 3. [MEHMET] lane extraction
    [lx, ly, rx, ry, lane_type] = mock_lane_extraction(enh); %#ok<ASGLU>

    % 4. [YAKUP] polynomial fit, smoothing, curvature, PID
    opts = struct('img_size', size(bev, [1 2]), 'speed', speed, 'target_speed', 20);
    [steering_angle, throttle, radius, offset, ~, pinfo] = ...
        yakup_poly_and_pid(lx, ly, rx, ry, dt, opts);
    target_speed = pinfo.target_speed;

    % 5. [MEHMET] HUD (only when debugging; costs time)
    if show_debug
        telem = struct('condition', condition, 'steer', steering_angle, ...
            'throttle', throttle, 'radius', radius, 'offset', offset);
        imshow(mock_hud_overlay(frame, tform, lx, ly, rx, ry, telem)); drawnow limitrate;
    end

    % timing (visible in the MATLAB Command Window when run natively; the
    % Python bridge prints the same number via the 6th output)
    loop_ms = toc(t0) * 1000;
    if verbose
        fprintf('[pipeline] %6.1f ms  (%5.1f FPS)  env=%s\n', ...
                loop_ms, 1000/max(loop_ms, eps), condition);
    end
end
