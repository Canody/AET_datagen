function val = randfromto(sz, val_range)
%RANDFROMTO 此处显示有关此函数的摘要
%   此处显示详细说明
val = rand(sz);
maxval = max(val_range);
minval = min(val_range);
val = val .* (maxval-minval) + minval;
end

