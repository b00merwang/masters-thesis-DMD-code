clear; clc; close all;

data_folder = fullfile(thesis_drive_root(),'diff');
snapshot_file = 'kolmogorov_velocity_snapshots.mat';

k = 256;
snapshot_indices = 1000:1500;

% Verified using the uploaded bin01000.
% The original readdens.m file remains unchanged.
reader_fields = [1 3];

if isfile(snapshot_file)

    C = load(snapshot_file, ...
        'Q','k','snapshot_indices','reader_fields');

    assert(C.k == k ...
        && isequal(C.snapshot_indices,snapshot_indices) ...
        && isequal(C.reader_fields,reader_fields), ...
        'The saved snapshot file uses different data or velocity fields.');

    Q = C.Q;
    clear C

    disp('Loaded the saved velocity snapshots.');

else

    assert(isfolder(data_folder), ...
        'Could not find %s.',data_folder);

    Q = zeros(2*k*k,length(snapshot_indices));

    expected_bytes = 3*k*k*8;

    for j = 1:length(snapshot_indices)

        filename = fullfile(data_folder, ...
            sprintf('bin%05d',snapshot_indices(j)));

        fid = fopen(filename,'rb','ieee-le');

        assert(fid ~= -1, ...
            'Could not open %s.',filename);

        % Record marker, three fields, matching end marker.
        record_start = fread(fid,1,'uint32');
        data = fread(fid,3*k*k,'double');
        record_end = fread(fid,1,'uint32');

        fclose(fid);

        assert(isequal(record_start,expected_bytes) ...
            && isequal(record_end,record_start) ...
            && numel(data) == 3*k*k, ...
            'Unexpected binary record format in %s.',filename);

        data = reshape(data,k,k,3);

        u = data(:,:,1);
        v = data(:,:,3);

        Q(:,j) = [u(:);v(:)];

        if j == 1 || mod(j,50) == 0 ...
                || j == length(snapshot_indices)

            fprintf('Loaded snapshot %d of %d.\n', ...
                j,length(snapshot_indices));

        end

    end

    assert(all(isfinite(Q(:))), ...
        'The snapshots contain nonfinite values.');

    save(snapshot_file,'Q','k','snapshot_indices', ...
        'reader_fields','data_folder','-v7.3');

    clear data u v record_start record_end

end

assert(isequal(size(Q), ...
    [2*k*k,length(snapshot_indices)]));

assert(all(isfinite(Q(:))), ...
    'The snapshots contain nonfinite values.');

% Chronological outer 80/20 split.
% The training prefix contains fitting and validation data.
n_snapshots = size(Q,2);

n_train = floor(0.8*n_snapshots);
n_test = n_snapshots-n_train;

% Reserve the final 20 percent of that prefix for validation.
n_fit = floor(0.8*n_train);
n_validation = n_train-n_fit;

fit_indices = 1:n_fit;
validation_indices = n_fit+1:n_train;
test_indices = n_train+1:n_snapshots;

block = [
    "Fitting"
    "Validation"
    "Test"];

first_snapshot = [1;n_fit+1;n_train+1];
last_snapshot = [n_fit;n_train;n_snapshots];

count = [n_fit;n_validation;n_test];

first_bin_number = reshape( ...
    snapshot_indices(first_snapshot),[],1);

last_bin_number = reshape( ...
    snapshot_indices(last_snapshot),[],1);

split_table = table( ...
    block,count,first_snapshot,last_snapshot, ...
    first_bin_number,last_bin_number)

% Same uncentered snapshot convention as the earlier runs.
mean_removed = false;

% This record was used in earlier exploratory experiments.
previously_explored_record = true;

% Physical snapshot spacing has not been confirmed.
dt = NaN;

disp('Computing SVD using fitting snapshots only...');

tic

[U_fit,S_fit,~] = svd(Q(:,fit_indices),'econ');

svd_seconds = toc;

singular_values = diag(S_fit);

clear S_fit

cumulative_energy = cumsum(singular_values.^2) ...
    /sum(singular_values.^2);

modes_90 = find(cumulative_energy >= 0.90,1);
modes_95 = find(cumulative_energy >= 0.95,1);
modes_99 = find(cumulative_energy >= 0.99,1);

% Numerical rank is a diagnostic, not the chosen reduced rank.
tolerance = max(size(Q,1),n_fit) ...
    *eps(singular_values(1));

numerical_rank = sum(singular_values > tolerance);

size_Q = size(Q)

n_fit
n_validation
n_test

numerical_rank

first_ten = singular_values( ...
    1:min(10,length(singular_values)))

modes_90
modes_95
modes_99

svd_seconds

% The next block will compare ranks using validation data.
results_file = 'kolmogorov_flow_01_svd_results.mat';

save(results_file,'snapshot_file','data_folder', ...
    'k','snapshot_indices','reader_fields', ...
    'n_snapshots','n_train','n_fit','n_validation','n_test', ...
    'fit_indices','validation_indices','test_indices', ...
    'split_table','U_fit','singular_values', ...
    'cumulative_energy','numerical_rank', ...
    'modes_90','modes_95','modes_99','mean_removed', ...
    'previously_explored_record','dt','svd_seconds','-v7.3');

figure

plot(singular_values)

xlabel('Mode index')
ylabel('Singular value')
title('Kolmogorov flow: fitting snapshots only')

figure

plot(cumulative_energy)

xlabel('Number of modes')
ylabel('Cumulative energy fraction')
title('Kolmogorov flow: fitting snapshots only')

disp('Kolmogorov Code 1 finished.');