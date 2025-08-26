function sh = fftImRotate (image, rot)
% rot - degree of counter-clockwise rotation (in deg unit)
    [a, b, c, d] = fftImAffine.sheardecomposition(fftImAffine.rotdegmat(rot));
    assert(abs(d-1) <1e-6, 'function sheardegrot: rotation matrix should have det(m) == 1');
    sh = fftImAffine.fftImShear(image, 1, c);
    sh = fftImAffine.fftImShear(sh, 2, b);
    sh = fftImAffine.fftImShear(sh, 1, a);
end
