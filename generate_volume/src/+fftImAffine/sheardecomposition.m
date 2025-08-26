function [a, b, c, d] = sheardecomposition(m)
    mstart = m;
    d = det(m); % if <0 will fail below
    assert(d>0, 'function sheardecomposion requires det(m)>0');
    d = sqrt(d);
    m = m/d;
    if max(max(abs(m -eye(2)))) < 1e-6
        a = 0;
        b = 0;
        c = 0;
    else
        b = m(2,1); % will fail below if b = 0
        assert(not (b==0), 'function sheardecomposion requires m(2,1) != 0');
        a = (m(1,1)-1)/b;
        c = (m(2,2)-1)/b;
        % m = sa*sb*sc
    end
    assert (max(max(abs(mstart - d*[[1 a];[0 1]]* [[1 0];[b 1]]* [[1 c];[0 1]])))<1e-6, 'matrix decomposition error');
end
