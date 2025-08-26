function volume = sp2vol(symbols, positions, res, vol_size, b_factors)
    arguments (Input)
        symbols (:, 1) string
        positions (:, 3) double % unit: Å, must be centered
        res (1, 1) double = 0.3434
        vol_size (1, 1) int32 = 256
        b_factors (1, 2) double = [3, 3]
    end
    arguments (Output)
        volume (:, :, :) single {mustBeNonnegative}
    end

    if length(symbols) ~= length(positions)
        error("Symbols and positions are not equal in length");
    end
    n_atoms = length(positions);
    
    % transfer symbol to number and get height
    elements = unique(symbols);
    n_elements = length(elements);
    elements_number = zeros(1, n_elements);
    periodic_table = {'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dv', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg', 'Cn'};    
    for i = 1:n_elements
        elements_number(i) = find(strcmp(periodic_table, elements{i}));
    end
    symbols_number = zeros(size(symbols));
    for i = 1:n_atoms
        symbols_number(i) = find(strcmp(elements, symbols{i}));
    end
        
    heights = elements_number .^ 1.7;

    volume = Func_create_voxel_gau(positions', symbols_number', heights, b_factors, vol_size, res, 10);
    volume = single(volume);
end

%% 子函数
function volume = Func_create_voxel_gau(model, atomtype, Heights, Bfactors, volsize, Res, CropHalfWidth)
    % Liia update: modified by LLM
    % J.Lee, KAIST, 2020
    arguments (Input)
        model
        atomtype
        Heights {mustBePositive}
        Bfactors {mustBePositive}
        volsize
        Res
        CropHalfWidth
    end

    model = model / Res;
    FHeights = Heights;
    FWidths = Bfactors / (pi^2 * Res^2);

    if isscalar(volsize)
        volsize = [volsize, volsize, volsize];
    elseif length(volsize) ~= 3
        error('volsize should be either length 3 or length 1!');
    end

    min_x = 1 - (volsize(1) + 1) / 2;
    max_x = volsize(1) - (volsize(1) + 1) / 2;
    min_y = 1 - (volsize(2) + 1) / 2;
    max_y = volsize(2) - (volsize(2) + 1) / 2;
    min_z = 1 - (volsize(3) + 1) / 2;
    max_z = volsize(3) - (volsize(3) + 1) / 2;

    inInd = find(model(1,:) >= min_x & model(1,:) <= max_x & ...
                 model(2,:) >= min_y & model(2,:) <= max_y & ...
                 model(3,:) >= min_z & model(3,:) <= max_z);
    if isempty(inInd)
        volume = [];
        return;
    end

    calcModel = model(:, inInd);
    calcAtomtype = atomtype(inInd);
    ElementNumbers = max(calcAtomtype);

    finalvol_padded = zeros([volsize + (CropHalfWidth+1)*2, ElementNumbers]);

    cenPos = (size(finalvol_padded) + 1) / 2;
    cropIndRef = -CropHalfWidth:CropHalfWidth;
    [cropX, cropY, cropZ] = ndgrid(cropIndRef, cropIndRef, cropIndRef);

    for i = 1:size(calcModel, 2)
        currPos = calcModel(:, i) + cenPos(1:3)';
        currRndPos = round(currPos);
        cropInd1 = cropIndRef + currRndPos(1);
        cropInd2 = cropIndRef + currRndPos(2);
        cropInd3 = cropIndRef + currRndPos(3);

        diffPos = currPos - currRndPos;

        gaussCalc = FHeights(calcAtomtype(i)) * ...
            exp(-((cropX - diffPos(1)).^2 + (cropY - diffPos(2)).^2 + (cropZ - diffPos(3)).^2) ...
            / FWidths(calcAtomtype(i)));

        finalvol_padded(cropInd1, cropInd2, cropInd3, calcAtomtype(i)) = ...
            finalvol_padded(cropInd1, cropInd2, cropInd3, calcAtomtype(i)) + gaussCalc;
    end

    volume = sum(finalvol_padded, 4);
    volume = My_stripzero(volume, volsize);
end