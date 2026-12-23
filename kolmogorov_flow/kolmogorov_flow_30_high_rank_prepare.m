% Higher-rank Kolmogorov DMD comparison.
% Fitting: snapshots 1:320.
% Validation: snapshots 321:400.
% No test evaluation or NN training in this block.

clear; clc;

make_plots = true;
r_values = [18 50 100 150];
w = 200;
history_length = 5;
horizons = [1 5 10 20];
batch_size = 16;

out = fullfile(pwd,'kolmogorov_high_rank_results');

%% Load the original fitting-only POD basis

source_file = chooseFile( ...
    fullfile(pwd,'kolmogorov_flow_01_svd_results.mat'), ...
    'Select the original Kolmogorov Code 1 SVD results');

S = load(source_file,'snapshot_file','n_fit','n_train','k', ...
    'reader_fields','mean_removed','snapshot_indices','numerical_rank');

assert(S.n_fit == 320 && S.n_train == 400, ...
    'Expected fitting snapshots 1:320 and validation snapshots 321:400.');

assert(S.k == 256 && ~S.mean_removed ...
    && isequal(S.reader_fields(:)',[1 3]), ...
    'Use the original uncentered velocity data with fields 1 and 3.');

assert(max(r_values) <= S.numerical_rank);
assert(w >= max(r_values) && w+history_length < S.n_fit);

n_fit = S.n_fit;
n_development = S.n_train;

forecast_steps = max(horizons);
origins = n_fit:forecast_steps:n_development-forecast_steps;

assert(isequal(origins,320:20:380));

%% Locate the saved velocity snapshots

snapshot_file = char(S.snapshot_file);

if ~isfile(snapshot_file)
    [~,name,ext] = fileparts(snapshot_file);
    snapshot_file = fullfile(fileparts(source_file),[name ext]);
end

snapshot_file = chooseFile(snapshot_file, ...
    'Select kolmogorov_velocity_snapshots.mat');

Qfile = matfile(snapshot_file);

cache_fields = Qfile.reader_fields;
assert(isequal(cache_fields(:)',[1 3]));

cache_indices = Qfile.snapshot_indices;

assert(isequal(cache_indices(1:n_development), ...
    S.snapshot_indices(1:n_development)));

dimensions = size(Qfile,'Q');

assert(dimensions(1) == 2*S.k^2 ...
    && dimensions(2) >= n_development);

fprintf('Loading fitting POD modes 1:%d...\n',max(r_values));

Ufile = matfile(source_file);
P = double(Ufile.U_fit(:,1:max(r_values)));

orthogonality_error = norm(P'*P-eye(max(r_values)),'fro');

assert(orthogonality_error < 1e-8, ...
    'The saved POD basis is not orthonormal.');

%% Project fitting and validation snapshots

% Test snapshots 401:501 are not read.

B_all = zeros(max(r_values),n_development);
snapshot_energy = zeros(1,n_development);

for first = 1:batch_size:n_development

    last = min(first+batch_size-1,n_development);

    Q = double(Qfile.Q(:,first:last));

    assert(all(isfinite(Q(:))));

    B_all(:,first:last) = P'*Q;
    snapshot_energy(first:last) = sum(Q.^2,1);

    if last == n_development || mod(last,80) == 0
        fprintf('Projected snapshots through %d of %d.\n', ...
            last,n_development);
    end

end

assert(all(snapshot_energy > 0));

clear P Q

%% Save field-error terms for validation scoring

% These measured future differences are used only for scoring.
% Autonomous forecasts receive no observations after their origins.

target_snapshots = origins+(1:forecast_steps)';

field_energy = reshape( ...
    snapshot_energy(target_snapshots),1,forecast_steps,[]);

persistence_energy = zeros(size(field_energy));

rolling_persistence_energy = zeros( ...
    1,1,n_development-n_fit);

for j = 1:numel(origins)

    origin = origins(j);
    target = target_snapshots(:,j)';

    Q0 = double(Qfile.Q(:,origin));
    Q1 = double(Qfile.Q(:,target));

    persistence_energy(1,:,j) = sum((Q0-Q1).^2,1);

    previous_Q = [Q0,Q1(:,1:end-1)];
    slots = target-n_fit;

    rolling_persistence_energy(1,1,slots) = ...
        reshape(sum((previous_Q-Q1).^2,1),1,1,[]);

end

clear Q0 Q1 previous_Q

%% Allocate results

n_ranks = numel(r_values);

n_operators = n_development-w;
n_fitting_operators = n_fit-w;
n_fitting_examples = n_fitting_operators-history_length;

A_sequences = cell(n_ranks,1);
geometry = cell(n_ranks,1);

condition_numbers = Inf(n_ranks,n_operators);
fit_errors = NaN(n_ranks,n_operators);

rank_rows = zeros(n_ranks,6);
window_rows = NaN(n_ranks,10);
baseline_rows = NaN(n_ranks*numel(horizons),9);
check_rows = zeros(n_ranks,3);

%% Compare ranks

for j = 1:n_ranks

    r = r_values(j);

    fprintf('\nPreparing rank %d, window %d...\n',r,w);

    B = B_all(1:r,:);

    projection_energy = nonnegativeEnergy( ...
        snapshot_energy-sum(B.^2,1),snapshot_energy);

    fit_energy = sum(snapshot_energy(1:n_fit));
    val_energy = sum(snapshot_energy(n_fit+1:n_development));

    rank_rows(j,:) = [ ...
        r, ...
        r*r, ...
        1-sum(projection_energy(1:n_fit))/fit_energy, ...
        sqrt(sum(projection_energy(1:n_fit))/fit_energy), ...
        sqrt(sum(projection_energy(n_fit+1:end))/val_energy), ...
        max(sqrt(projection_energy(n_fit+1:end) ...
            ./snapshot_energy(n_fit+1:end)))];

    % Scalar terms needed for later NN field-error calculations.
    G.field_energy = field_energy;

    G.projection_energy = reshape( ...
        projection_energy(target_snapshots),1,forecast_steps,[]);

    G.persistence_energy = persistence_energy;
    G.unresolved_energy = zeros(size(field_energy));

    G.rolling_field_energy = reshape( ...
        snapshot_energy(n_fit+1:end),1,1,[]);

    G.rolling_projection_energy = reshape( ...
        projection_energy(n_fit+1:end),1,1,[]);

    G.rolling_persistence_energy = rolling_persistence_energy;

    G.rolling_unresolved_energy = zeros( ...
        size(rolling_persistence_energy));

    for v = 1:numel(origins)

        target = target_snapshots(:,v)';

        resolved_change = sum( ...
            (B(:,origins(v))-B(:,target)).^2,1);

        G.unresolved_energy(1,:,v) = nonnegativeEnergy( ...
            persistence_energy(1,:,v)-resolved_change, ...
            snapshot_energy(target));

        slots = target-n_fit;

        step_energy = reshape( ...
            rolling_persistence_energy(1,1,slots),1,[]);

        resolved_step = sum( ...
            (B(:,target-1)-B(:,target)).^2,1);

        G.rolling_unresolved_energy(1,1,slots) = reshape( ...
            nonnegativeEnergy(step_energy-resolved_step, ...
                snapshot_energy(target)),1,1,[]);

    end

    geometry{j} = G;

    %% Sliding-window DMD operators

    A_sequence = NaN(r*r,n_operators);

    valid_case = true;
    minimum_local_rank = r;

    maximum_difference = 0;
    checked_windows = 0;

    for k = 1:n_operators

        X = B(:,k:k+w-1);
        Y = B(:,k+1:k+w);

        [U,D,V] = svd(X,'econ');
        s = diag(D);

        local_rank = sum(s > max(size(X))*eps(s(1)));

        minimum_local_rank = min( ...
            minimum_local_rank,local_rank);

        if local_rank < r

            valid_case = false;

            fprintf( ...
                '  Window %d has rank %d, below requested %d.\n', ...
                k,local_rank,r);

        else

            % Least squares in the fixed fitting POD coordinates.
            A = ((Y*V)./s')*U';

            A_sequence(:,k) = A(:);

            condition_numbers(j,k) = s(1)/s(end);

            fit_errors(j,k) = norm(Y-A*X,'fro') ...
                /max(norm(Y,'fro'),eps);

            % Independently check three windows using matrix division.
            if ismember(k,[1 n_fitting_operators n_operators])

                Acheck = Y/X;

                maximum_difference = max(maximum_difference, ...
                    norm(A-Acheck,'fro') ...
                    /max(norm(Acheck,'fro'),eps));

                checked_windows = checked_windows+1;

            end

        end

        if mod(k,25) == 0 || k == n_operators
            fprintf('  Finished operator %d of %d.\n', ...
                k,n_operators);
        end

    end

    A_sequences{j} = A_sequence;

    fitting = 1:n_fitting_operators;
    validation = n_fitting_operators+1:n_operators;

    window_rows(j,:) = [ ...
        r, ...
        w, ...
        n_fitting_operators, ...
        n_fitting_examples, ...
        minimum_local_rank, ...
        max(condition_numbers(j,fitting)), ...
        max(condition_numbers(j,validation)), ...
        max(fit_errors(j,fitting)), ...
        max(fit_errors(j,validation)), ...
        valid_case];

    check_rows(j,:) = [ ...
        r,checked_windows,maximum_difference];

    rows = (j-1)*numel(horizons)+(1:numel(horizons));

    baseline_rows(rows,1:2) = [ ...
        repmat(r,numel(horizons),1),horizons'];

    if valid_case
        baseline_rows(rows,3:end) = fieldBaselines( ...
            A_sequence,B,G,w,origins,horizons);
    end

    fprintf( ...
        'Finished rank %d. Full row rank in all windows: %d.\n', ...
        r,valid_case);

end

%% Tables

rank_table = array2table(rank_rows,'VariableNames', ...
    {'r','operator_entries','fitting_energy_fraction', ...
    'fitting_projection_error','validation_projection_error', ...
    'max_validation_snapshot_error'})

window_table = array2table(window_rows,'VariableNames', ...
    {'r','w','n_fitting_operators','n_fitting_examples', ...
    'minimum_window_rank','max_fitting_condition', ...
    'max_validation_condition','max_fitting_fit_error', ...
    'max_validation_fit_error','valid_case'})

baseline_table = array2table(baseline_rows,'VariableNames', ...
    {'r','steps','frozen_error_B','frozen_standard_error_Q', ...
    'frozen_preserved_error_Q','persistence_error_Q', ...
    'actual_standard_error_Q','actual_preserved_error_Q', ...
    'projection_error_Q'});

validation_table = baseline_table( ...
    baseline_table.steps == forecast_steps,:)

verification_table = array2table(check_rows,'VariableNames', ...
    {'r','checked_windows','max_relative_least_squares_difference'})

%% Save before plotting

settings.ranks = r_values;
settings.w = w;
settings.history_length = history_length;
settings.horizons = horizons;
settings.origins = origins;

settings.n_fit = n_fit;
settings.n_development = n_development;

settings.basis_source = ...
    'Original uncentered POD basis fitted to snapshots 1:320';

settings.predictor_inputs = ...
    'Past operator values only. No physical metadata.';

settings.physics_constraint = 'None';
settings.test_evaluated = false;
settings.previously_explored_record = true;

settings.operator_index_rule = ...
    'Column k ends at snapshot w+k';

settings.fitting_target_snapshots = ...
    w+(history_length+1:n_fitting_operators);

assert(isequal(settings.fitting_target_snapshots,206:320));
assert(n_fitting_examples == 115);

if ~isfolder(out)
    mkdir(out);
end

save(fullfile(out,'high_rank_dmd_prepared.mat'), ...
    'settings','source_file','snapshot_file','B_all', ...
    'A_sequences','geometry','condition_numbers','fit_errors', ...
    'snapshot_energy','target_snapshots','orthogonality_error', ...
    'rank_table','window_table','baseline_table', ...
    'validation_table','verification_table','-v7.3');

writetable(rank_table,fullfile(out,'rank_table.csv'));
writetable(window_table,fullfile(out,'window_table.csv'));
writetable(baseline_table,fullfile(out,'baseline_table.csv'));
writetable(verification_table,fullfile(out,'verification_table.csv'));

fprintf('\nSaved results in %s\n',out);

disp('Rank 18 is a new control using the same 200-pair window.');
disp('Preserved reconstruction retains the observed unresolved field.');
disp('Measured future operators are diagnostic only.');
disp('No NN training or test scoring was performed.');

%% Native MATLAB plots

if make_plots

    figure('Color','w','Name','Higher POD ranks');

    subplot(1,2,1)

    plot(r_values,rank_table.fitting_projection_error, ...
        'o-','LineWidth',1.2)

    hold on

    plot(r_values,rank_table.validation_projection_error, ...
        's-','LineWidth',1.2)

    hold off
    grid on

    xlabel('POD modes')
    ylabel('Relative projection error')
    legend('Fitting','Validation','Location','best')

    subplot(1,2,2)

    semilogy(r_values,window_table.max_fitting_condition, ...
        'o-','LineWidth',1.2)

    hold on

    semilogy(r_values,window_table.max_validation_condition, ...
        's-','LineWidth',1.2)

    hold off
    grid on

    xlabel('POD modes')
    ylabel('Maximum window condition number')
    legend('Fitting','Validation','Location','best')

    figure('Color','w','Name','Higher-rank DMD validation');

    for j = 1:n_ranks

        subplot(2,2,j)

        rows = baseline_table.r == r_values(j);
        T = baseline_table(rows,:);

        plot( ...
            T.steps,T.frozen_standard_error_Q,'o-', ...
            T.steps,T.frozen_preserved_error_Q,'s-', ...
            T.steps,T.persistence_error_Q,'--', ...
            T.steps,T.actual_standard_error_Q,':', ...
            'LineWidth',1.2)

        grid on

        xlabel('Forecast steps')
        ylabel('Relative field error')
        title(sprintf('r = %d, w = %d',r_values(j),w))

        legend( ...
            'Frozen: standard', ...
            'Frozen: preserved', ...
            'Field persistence', ...
            'Measured operators: standard', ...
            'Location','best')

    end

end

disp('High-rank preparation finished.');

%% Local functions

function values = fieldBaselines(sequence,B,G,w,origins,horizons)

    r = size(B,1);
    H = max(horizons);

    frozen = zeros(r,H,numel(origins));
    actual = frozen;
    reference = frozen;

    for j = 1:numel(origins)

        origin = origins(j);
        index = origin-w;

        A0 = reshape(sequence(:,index),r,r);

        bf = B(:,origin);
        ba = bf;

        for h = 1:H

            bf = A0*bf;

            % Future measured operators are used only for this diagnostic.
            ba = reshape(sequence(:,index+h),r,r)*ba;

            frozen(:,h,j) = bf;
            actual(:,h,j) = ba;
            reference(:,h,j) = B(:,origin+h);

        end

    end

    values = NaN(numel(horizons),7);

    for j = 1:numel(horizons)

        h = horizons(j);

        energy = sum(G.field_energy(:,1:h,:),'all');
        projection = sum(G.projection_energy(:,1:h,:),'all');
        unresolved = sum(G.unresolved_energy(:,1:h,:),'all');

        truth = reference(:,1:h,:);

        df = frozen(:,1:h,:)-truth;
        da = actual(:,1:h,:)-truth;

        ef = norm(df(:));
        ea = norm(da(:));

        values(j,:) = [ ...
            ef/max(norm(truth(:)),eps), ...
            hypot(ef,sqrt(projection))/sqrt(energy), ...
            hypot(ef,sqrt(unresolved))/sqrt(energy), ...
            sqrt(sum(G.persistence_energy(:,1:h,:),'all')/energy), ...
            hypot(ea,sqrt(projection))/sqrt(energy), ...
            hypot(ea,sqrt(unresolved))/sqrt(energy), ...
            sqrt(projection/energy)];

    end

end

function energy = nonnegativeEnergy(energy,reference)

    assert(all(energy(:) >= -1e-9*max(reference(:))), ...
        'Inconsistent projection energies. Check the source files.');

    energy = max(energy,0);

end

function path = chooseFile(path,message)

    if isfile(path)
        return
    end

    [file,folder] = uigetfile('*.mat',message);

    assert(~isequal(file,0),'No file selected.');

    path = fullfile(folder,file);

end