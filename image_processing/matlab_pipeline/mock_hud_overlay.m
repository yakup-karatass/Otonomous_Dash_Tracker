function out = mock_hud_overlay(frame, tform, left_x, left_y, right_x, right_y, telem)
%MOCK_HUD_OVERLAY  [MEHMET - MOCK] Green corridor + minimal text HUD.
%   Fits quick polynomials, fills the corridor in the BEV, warps it back with
%   the inverse homography (M^-1) and blends it on the original frame.
%   telem : struct with fields condition, steer, throttle, radius, offset

    out = frame;
    if numel(left_y) > 15 && numel(right_y) > 15
        ys = (0:359).';  bevSize = [360 640];
        pl = polyfit(double(left_y),  double(left_x),  2);
        pr = polyfit(double(right_y), double(right_x), 2);
        poly = [polyval(pl, ys) ys; flipud([polyval(pr, ys) ys])];
        corridor = poly2mask(poly(:,1), poly(:,2), bevSize(1), bevSize(2));
        back = imwarp(uint8(corridor)*255, invert(tform), ...
                      'OutputView', imref2d(size(frame, [1 2])));
        g = out(:,:,2); g(back > 0) = min(255, g(back > 0)*0.5 + 120);
        out(:,:,2) = g;
    end
    txt = sprintf('%s | steer %+.2f | thr %.2f | R %.0fm | off %+.2fm', ...
        telem.condition, telem.steer, telem.throttle, telem.radius, telem.offset);
    out = insertText(out, [2 2], txt, 'FontSize', 9, 'TextColor', 'white', ...
                     'BoxColor', 'black', 'BoxOpacity', 0.5);
end
