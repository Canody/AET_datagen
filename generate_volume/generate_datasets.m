%% parameters
DG = GCN_DATAGEN('my_dataset');
DG.source_folder = '.\';

DG.load_parameters();

%% p1 load atoms
DG.load_atoms();

%% p2 generate std volume
DG.generate_std_volume();

%% p3 create projections
DG.generate_projections();

%% p4 reconstruction
DG.generate_rec_volume();

%% p5 trace
DG.generate_input();

%% p6 match
DG.generate_target();

%% p7 kmeans comparison
DG.generate_kmeans();

%% 