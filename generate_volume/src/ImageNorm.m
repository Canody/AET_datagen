function FinalImage = ImageNorm(Image,Value,varargin)
if numel(varargin)>0
    normalizeGoal=varargin{1};
else
    normalizeGoal=[1:size(Image,2)];
end

FinalImage = zeros(size(Image));
if numel(size(Image)) == 3
    for i = 1:size(Image,3)
        sumImage=sum(sum(Image(:,normalizeGoal,i)));
        FinalImage(:,:,i) = Image(:,:,i) * Value / sumImage;
    end
else
    if numel(size(Image)) == 2
        sumImage=sum(sum(Image(:,normalizeGoal)));
        FinalImage = Image * Value / sumImage;
    else
        fprintf('Image can only be 2D or 3D! \n');
    end
end
end