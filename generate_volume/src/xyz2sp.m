function [symbols, positions] = xyz2sp(xyz_file_path)
    arguments (Input)
        xyz_file_path string {mustBeFile}
    end
    arguments (Output)
        symbols (:, 1) string
        positions (:, 3) double % positions 的单位是 Å
    end
    
    file_id = fopen(xyz_file_path, 'r');
    n_atoms = int32(str2double(fgetl(file_id)));  % 第一行 -> n_atoms
    fgetl(file_id);  % 跳过第二行
    % 使用 textscan 批量读取数据
    formatSpec = '%s %f %f %f %f %f %f %f %f';  % species:S:1:pos:R:3:tags:I:1:energies:R:1:forces:R:3
    data = textscan(file_id, formatSpec, n_atoms);
    fclose(file_id);

    symbols = string(data{1});  % 读取符号
    positions = [data{2}, data{3}, data{4}];

end