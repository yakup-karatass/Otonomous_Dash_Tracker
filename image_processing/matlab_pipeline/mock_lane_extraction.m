function [left_x, left_y, right_x, right_y, lane_type, mask] = mock_lane_extraction(img)
%MOCK_LANE_EXTRACTION  [MEHMET - MOCK] Lightweight lane pixel extractor.
%   Placeholder with the final interface. Uses a white/yellow colour threshold
%   plus a simplified sliding-window search (no bilateral/Sobel/HLS pipeline).
%   lane_type : 'Dashed' | 'Solid' (from vertical coverage of the left line)

    [H, W, ~] = size(img);
    hsv  = rgb2hsv(img);
    white  = hsv(:,:,3) > 0.75 & hsv(:,:,2) < 0.25;
    yellow = hsv(:,:,1) > 0.10 & hsv(:,:,1) < 0.20 & hsv(:,:,2) > 0.35 & hsv(:,:,3) > 0.4;
    mask = white | yellow;
    mask(1:round(0.05*H), :) = false;

    % starting columns from histogram of the bottom half
    hist = sum(mask(round(H/2):end, :), 1);
    mid  = round(W/2);
    [pl, xl] = max(hist(1:mid));
    [pr, xr] = max(hist(mid+1:end)); xr = xr + mid;
    if pl == 0, xl = round(0.25*W); end
    if pr == 0, xr = round(0.75*W); end

    nWin = 9; winH = floor(H/nWin); margin = round(0.08*W); minpix = 20;
    [yy, xx] = find(mask);
    L = false(size(yy)); R = false(size(yy));
    covered = 0;
    for k = 0:nWin-1
        y1 = H - (k+1)*winH; y2 = H - k*winH;
        inY = yy > y1 & yy <= y2;
        inL = inY & abs(xx - xl) < margin;
        inR = inY & abs(xx - xr) < margin;
        L = L | inL;  R = R | inR;
        if nnz(inL) > minpix, xl = round(mean(xx(inL))); covered = covered + 1; end
        if nnz(inR) > minpix, xr = round(mean(xx(inR))); end
    end
    left_x = xx(L); left_y = yy(L); right_x = xx(R); right_y = yy(R);
    if covered >= 0.8*nWin, lane_type = 'Solid'; else, lane_type = 'Dashed'; end
end
