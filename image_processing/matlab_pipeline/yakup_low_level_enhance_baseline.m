function [enhanced, condition, info] = yakup_low_level_enhance_baseline(bev_rgb)
%yakup_low_level_enhance_baseline  Diagnose lighting (day/night/fog) and enhance.
%   [enhanced, condition, info] = yakup_low_level_enhance_baseline(bev_rgb)
%
%   bev_rgb   : bird's-eye RGB uint8 image (HxWx3)
%   enhanced  : RGB uint8 image, same size
%   condition : 'day' | 'night' | 'fog'
%   info      : struct (V_mean, V_std, dark_mean, clip_limit)
%
%   Diagnosis (V = HSV value channel, scaled 0..255):
%     night : V_mean < 60                      -> CLAHE ClipLimit 3.0
%     fog   : low contrast (V_std small) AND bright, hazy dark channel
%                                              -> imreducehaze, then CLAHE 1.5
%     day   : otherwise                        -> CLAHE ClipLimit 1.5
%   CLAHE (adapthisteq) is applied on the L channel in CIE-LAB only, so
%   colour (yellow/white lane hue) is preserved.
%   Requires: Image Processing Toolbox.

    % ---- thresholds (tunable) --------------------------------------------
    T_NIGHT_VMEAN = 60;     % V_mean below this -> night
    T_FOG_VSTD    = 40;     % contrast (std of V) below this ...
    T_FOG_VMEAN   = 110;    % ... and brightness above this ...
    T_FOG_DARKCH  = 0.35;   % ... and mean dark channel above this -> fog
    CLIP_NIGHT    = 3.0;
    CLIP_DAY      = 1.5;

    if ~isa(bev_rgb, 'uint8'), bev_rgb = im2uint8(bev_rgb); end

    % ---- 1. diagnosis -----------------------------------------------------
    V        = max(bev_rgb, [], 3);                 % HSV V channel (uint8)
    V_mean   = mean(V(:));
    V_std    = std(double(V(:)));
    dark_mean = mean2(im2double(ordfilt2(min(bev_rgb, [], 3), 1, ones(7))));

    if V_mean < T_NIGHT_VMEAN
        condition = 'night';
    elseif V_std < T_FOG_VSTD && V_mean > T_FOG_VMEAN && dark_mean > T_FOG_DARKCH
        condition = 'fog';
    else
        condition = 'day';
    end

    % ---- 2. enhancement ---------------------------------------------------
    img = bev_rgb;
    switch condition
        case 'night', clip = CLIP_NIGHT;
        case 'fog'
            img  = imreducehaze(img);               % Dark Channel Prior
            clip = CLIP_DAY;
        otherwise,    clip = CLIP_DAY;
    end

    lab = rgb2lab(img);                             % L in [0,100]
    L   = lab(:,:,1) / 100;
    % NOTE: MATLAB's ClipLimit is normalised to [0,1] (default 0.01), whereas
    % the project spec uses OpenCV-style values (3.0 / 1.5). They are mapped
    % by a x0.01 factor -> 0.03 (night) and 0.015 (day).
    L   = adapthisteq(L, 'ClipLimit', clip * 0.01, ...
                         'NumTiles', [8 8], 'Distribution', 'uniform');
    lab(:,:,1) = L * 100;
    enhanced   = im2uint8(lab2rgb(lab));

    info = struct('V_mean', V_mean, 'V_std', V_std, ...
                  'dark_mean', dark_mean, 'clip_limit', clip);
end

