function [bev, tform] = mock_ipm_transform(frame)
%MOCK_IPM_TRANSFORM  [MEHMET - MOCK] Bird's-eye view via a fixed homography.
%   Placeholder with the final interface: [bev, tform] = f(frame).
%   tform maps camera -> BEV; its inverse (M^-1) is used by the HUD module.
%   Hard-coded trapezoid tuned roughly for the Udacity centre camera (320x160).

    [h, w, ~] = size(frame);
    sx = w/320; sy = h/160;
    src = [ 15 160;  305 160;  205  78;  115  78] .* [sx sy];   % x,y
    BEV_H = 360; BEV_W = 640;
    dst = [160 BEV_H; 480 BEV_H; 480 0; 160 0];

    tform = fitgeotform2d(src, dst, 'projective');
    bev   = imwarp(frame, tform, 'OutputView', imref2d([BEV_H BEV_W]));
end
