function [enhanced, condition, info] = yakup_low_level_enhance(bev_rgb, method)
%YAKUP_LOW_LEVEL_ENHANCE  Fast lighting diagnosis (day/night/fog) + enhancement.
%   [enhanced, condition, info] = yakup_low_level_enhance(bev_rgb)
%   [...] = yakup_low_level_enhance(bev_rgb, 'lab')   % Sprint-2 style, for A/B
%
%   bev_rgb   : bird's-eye RGB uint8 image (HxWx3)
%   enhanced  : RGB uint8, same size
%   condition : 'day' | 'night' | 'fog'
%   info      : struct(V_mean, V_std, dark_mean, clip_limit, method)
%
%   Diagnosis (V = HSV value = max(R,G,B), 0..255):
%     night : V_mean < 60                         -> CLAHE ClipLimit 3.0
%     fog   : low contrast, bright, hazy dark ch. -> dehaze, then CLAHE 1.5
%     day   : otherwise                           -> CLAHE ClipLimit 1.5
%   MATLAB maps the spec's ClipLimit (3.0 / 1.5) by x0.01 (adapthisteq is 0..1).
%
%   ---------------------------------------------------------------------
%   PROFILING NOTES (360x640 BEV, median of 40 runs, R2025b, this PC)
%   Sprint 2 version : 94-117 ms day/night (rgb2lab + double adapthisteq +
%                      lab2rgb + full-res 7x7 ordfilt2 dark channel), + fog
%                      dehaze on top.
%   Where the time went (full-res):   rgb2lab/lab2rgb  ~dominant
%                                     ordfilt2 dark channel   ~ large
%                                     adapthisteq on double   ~ large
%   Sprint 3 changes:
%     1. Diagnosis on a 4x strided thumbnail (90x160): V_mean, V_std and the
%        dark channel cost ~1 ms instead of scanning 230k pixels 3 times.
%     2. No LAB round trip. CLAHE runs on the uint8 luma only, on a 0.5x
%        strided copy, bilinearly upsampled, and is re-applied to the colour
%        image as a per-pixel gain  out = rgb * (Y_clahe / Y)  (hue-preserving).
%     3. uint8 end to end; only a single-precision gain map is formed.
%     4. imreducehaze runs ONLY for 'fog', and on a 0.5x image (see below).
%   ---------------------------------------------------------------------
%   Requires: Image Processing Toolbox.

    if nargin < 2, method = 'luma'; end

    % ---- thresholds (tunable) --------------------------------------------
    T_NIGHT_VMEAN = 60;     % V_mean below this -> night
    T_FOG_VSTD    = 65;     % contrast (std of V) below this ... (was 40: missed
                            %   hazy frames with a sky/road gradient, std ~49)
    T_FOG_VMEAN   = 110;    % ... and brightness above this ...
    T_FOG_DARKCH  = 0.35;   % ... and mean dark channel above this -> fog
    CLIP_NIGHT    = 3.0;
    CLIP_DAY      = 1.5;
    MAX_GAIN      = 8;      % cap on per-pixel luma gain (noise protection)

    if ~isa(bev_rgb, 'uint8'), bev_rgb = im2uint8(bev_rgb); end

    % ---- 1. diagnosis on a 4x strided thumbnail ---------------------------
    thumb     = bev_rgb(1:4:end, 1:4:end, :);          % no filtering, no copy of full image
    V         = max(thumb, [], 3);                     % uint8
    V_mean    = mean(V(:));
    V_std     = std(double(V(:)));
    dark_mean = mean(imerode(min(thumb, [], 3), ones(3)), 'all') / 255;  % 3x3 @ 1/4 scale ~ 12 px patch

    if V_mean < T_NIGHT_VMEAN
        condition = 'night';
    elseif V_std < T_FOG_VSTD && V_mean > T_FOG_VMEAN && dark_mean > T_FOG_DARKCH
        condition = 'fog';
    else
        condition = 'day';
    end

    % ---- 2. selective dehazing (fog only) ---------------------------------
    img = bev_rgb;
    clip = CLIP_DAY;
    switch condition
        case 'night', clip = CLIP_NIGHT;
        case 'fog',   img  = fast_dehaze(img);
    end

    % ---- 3. CLAHE ---------------------------------------------------------
    if strcmp(method, 'lab')
        enhanced = clahe_lab(img, clip);               % reference implementation
    else
        enhanced = clahe_luma(img, clip, MAX_GAIN);    % fast path
    end

    info = struct('V_mean', V_mean, 'V_std', V_std, 'dark_mean', dark_mean, ...
                  'clip_limit', clip, 'method', method);
end

% ======================================================================
function out = clahe_luma(img, clip, maxGain)
% CLAHE on uint8 luma at half resolution, applied as a colour gain.
    Y     = rgb2gray(img);                                   % uint8
    Yh    = Y(1:2:end, 1:2:end);                             % strided 0.5x
    Yc    = adapthisteq(Yh, 'ClipLimit', clip*0.01, ...
                        'NumTiles', [8 8], 'Distribution', 'uniform');
    Yc    = imresize(Yc, size(Y), 'bilinear');               % back to full size (uint8)
    gain  = min(single(Yc) ./ max(single(Y), 1), maxGain);   % single precision
    out   = uint8(min(single(img) .* gain, 255));            % implicit expansion over RGB
end

function out = clahe_lab(img, clip)
% Sprint-2 reference path: full-res CLAHE on LAB L (kept for A/B checks).
    lab = rgb2lab(img);
    lab(:,:,1) = 100 * adapthisteq(lab(:,:,1)/100, 'ClipLimit', clip*0.01, ...
                        'NumTiles', [8 8], 'Distribution', 'uniform');
    out = im2uint8(lab2rgb(lab));
end

function out = fast_dehaze(img)
% Dark Channel Prior dehazing at 0.5x resolution, then bilinear upsample.
    small = img(1:2:end, 1:2:end, :);
    d     = imreducehaze(small);
    out   = imresize(d, [size(img,1) size(img,2)], 'bilinear');
end
