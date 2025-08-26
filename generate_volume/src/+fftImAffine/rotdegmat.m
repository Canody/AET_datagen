function m = rotdegmat(phideg)
    m = fftImAffine.rotmat(phideg*pi/180);
end

