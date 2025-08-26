function [d_set, fill_bg] = re_pre_bgsub(data, ori_conv_mask_stack, checksc)
    arguments
        data
        ori_conv_mask_stack
        checksc (1, 1) double = 0
    end
    
    reverse_str = '';
    d_set = zeros(size(data));
    fill_bg = zeros(size(data));
    
    if checksc == 1
        figure(4);
    end
    
    for i = 1:size(d_set, 3)
        % 只有在checksc为1时才输出进度信息
        if checksc == 1
            msg = sprintf('re-Pre-Background Subtraction: ProjNum = %.00f/%d', i, size(data, 3));
            fprintf([reverse_str, msg]);
            reverse_str = repmat(sprintf('\b'), 1, length(msg));
        end
        
        curr_img = squeeze(data(:, :, i));
        mask = squeeze(ori_conv_mask_stack(:, :, i));
    
        % 使用区域填充技术进行背景填充
        fill_img = regionfill(curr_img, mask);
        
        % 如果checksc为1，显示当前步骤的中间结果
        if checksc == 1
            subplot(221); imagesc(curr_img); axis image; title(sprintf('Curr Img %d', i));
            subplot(222); imagesc(mask); axis image; title(sprintf('Mask %d', i));
            subplot(223); imagesc(fill_img); axis image; title(sprintf('Fill Img %d', i));
            subplot(224); imagesc(fill_img .* mask); axis image; title(sprintf('Fill Img Mask %d', i));
        end
        
        % 背景减法
        d_set(:, :, i) = data(:, :, i) - fill_img; 
        
        % 保存填充后的背景图像
        fill_bg(:, :, i) = fill_img;
    end
    
    % 将所有小于0的值设置为0，避免负值
    d_set(d_set < 0) = 0;
    
    if checksc
        disp(' ');
    end
end
