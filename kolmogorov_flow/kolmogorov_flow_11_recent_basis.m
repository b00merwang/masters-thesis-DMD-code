clear; clc; close all;

data_file = 'kolmogorov_flow_04_nn_results.mat';
baseline_file = 'kolmogorov_flow_03_window_comparison_results.mat';

assert(isfile(data_file) && isfile(baseline_file), ...
    'Run Kolmogorov Codes 3 and 4 first.');

S = load(data_file,'P','r','w','H','origins','n_fit','n_train', ...
    'n_test','snapshot_file','dt','previously_explored_record');

T = load(baseline_file,'horizon_table','reader_fields', ...
    'snapshot_indices','mean_removed');

P_fixed = S.P;

r = S.r;
w = S.w;
H = S.H;

origins = S.origins(:)';

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;

snapshot_file = S.snapshot_file;
dt = S.dt;
previously_explored_record = S.previously_explored_record;

reader_fields = T.reader_fields;
snapshot_indices = T.snapshot_indices;

% Same rank, different observations for constructing the spatial basis.
lookback = 200;
horizons = [1 5 10 20];

basis_names = ["Original fitting";"Recent "+string(lookback)];

assert(isequal(reader_fields,[1 3]) && ~T.mean_removed);
assert(size(P_fixed,2) == r && lookback >= w+1);
assert(H == max(horizons));
assert(all(origins >= max(n_fit,lookback)));
assert(all(origins+H <= n_train));

% Check that forecast intervals cover validation once.
target_snapshots = reshape(origins(:)+(1:H),1,[]);
target_snapshots = sort(target_snapshots);

assert(isequal(target_snapshots,n_fit+1:n_train));

n_origins = length(origins);
n_basis = length(basis_names);
n_horizons = length(horizons);

projection_squared_error = zeros(n_basis,n_origins,H);
frozen_squared_error_B = zeros(n_basis,n_origins,H);
reference_energy_B = zeros(n_basis,n_origins,H);

field_energy = zeros(n_origins,H);
persistence_squared_error = zeros(n_origins,H);

projection_curve = zeros(n_basis,n_train-n_fit);
origin_values = zeros(n_basis*n_origins,9);

recent_bases = cell(n_origins,1);

frozen_operators = zeros(r,r,n_origins,n_basis);
frozen_coefficients = zeros(r,H,n_origins,n_basis);

svd_difference = zeros(n_basis,n_origins);

M = matfile(snapshot_file);

assert(isequal(M.reader_fields,reader_fields) ...
    && isequal(M.snapshot_indices,snapshot_indices));

disp('Comparing the original and recent spatial bases...');

for q = 1:n_origins

    origin = origins(q);
    first_recent = origin-lookback+1;

    % Only observations available at this origin enter the new basis.
    Q_past = M.Q(:,first_recent:origin);

    assert(all(isfinite(Q_past(:))));

    [P_recent,S_recent,~] = svd(Q_past,'econ');

    assert(S_recent(r,r) > max(size(Q_past))*eps(S_recent(1,1)), ...
        'The recent snapshot block has insufficient numerical rank.');

    P_recent = P_recent(:,1:r);
    recent_bases{q} = P_recent;

    clear S_recent

    % Future observations are used only for evaluation.
    Q_future = M.Q(:,origin+1:origin+H);

    assert(all(isfinite(Q_future(:))));

    field_energy(q,:) = sum(Q_future.^2,1);

    persistence_difference = Q_future-Q_past(:,end);

    persistence_squared_error(q,:) = ...
        sum(persistence_difference.^2,1);

    clear persistence_difference

    for j = 1:n_basis

        if j == 1

            P = P_fixed;
            basis_first = 1;
            basis_last = n_fit;

        else

            P = P_recent;
            basis_first = first_recent;
            basis_last = origin;

        end

        % Keep this basis fixed throughout the forecast.
        B_past = P'*Q_past;
        B_future = P'*Q_future;

        residual = Q_future-P*B_future;
        projection_energy = sum(residual.^2,1);

        clear residual

        % Both cases use the same final w snapshot pairs.
        X = B_past(:,end-w:end-1);
        Y = B_past(:,end-w+1:end);

        [Uk,Sk,Vk] = svd(X,'econ');

        assert(Sk(r,r) > max(size(X))*eps(Sk(1,1)), ...
            'The DMD window has insufficient numerical rank.');

        Atilde = Uk'*Y*Vk/Sk;

        % Express the operator in the current spatial basis.
        A_frozen = Uk*Atilde*Uk';

        svd_difference(j,q) = norm(A_frozen-Y/X,'fro');

        window_condition = Sk(1,1)/Sk(r,r);

        window_fit_error = ...
            norm(Y-A_frozen*X,'fro')/norm(Y,'fro');

        spectral_radius = max(abs(eig(A_frozen)));

        b = B_past(:,end);
        B_forecast = zeros(r,H);

        for step = 1:H

            b = A_frozen*b;
            B_forecast(:,step) = b;

        end

        assert(all(isfinite(B_forecast(:))), ...
            'A frozen-DMD forecast became nonfinite.');

        coefficient_error = sum((B_forecast-B_future).^2,1);

        projection_squared_error(j,q,:) = ...
            reshape(projection_energy,1,1,H);

        frozen_squared_error_B(j,q,:) = ...
            reshape(coefficient_error,1,1,H);

        reference_energy_B(j,q,:) = ...
            reshape(sum(B_future.^2,1),1,1,H);

        indices = origin-n_fit+(1:H);

        projection_curve(j,indices) = ...
            sqrt(projection_energy./field_energy(q,:));

        frozen_operators(:,:,q,j) = A_frozen;
        frozen_coefficients(:,:,q,j) = B_forecast;

        row = (j-1)*n_origins+q;

        origin_values(row,:) = [ ...
            origin,basis_first,basis_last, ...
            sqrt(sum(projection_energy)/sum(field_energy(q,:))), ...
            sqrt(sum(coefficient_error+projection_energy) ...
                /sum(field_energy(q,:))), ...
            sqrt(sum(persistence_squared_error(q,:)) ...
                /sum(field_energy(q,:))), ...
            window_condition,window_fit_error,spectral_radius];

    end

    fprintf('Finished validation origin %d of %d (snapshot %d).\n', ...
        q,n_origins,origin);

end

clear M Q_past Q_future B_past B_future P P_recent

basis = repelem(basis_names,n_origins);

origin_table = array2table(origin_values,'VariableNames', ...
    {'origin_snapshot','basis_first_snapshot','basis_last_snapshot', ...
    'projection_error_Q','frozen_error_Q','persistence_error_Q', ...
    'window_condition','window_fit_error','spectral_radius'});

origin_table = addvars(origin_table,basis,'Before',1)

% Pool squared errors across origins before taking relative norms.
horizon_values = zeros(n_basis*n_horizons,5);

for j = 1:n_basis

    for l = 1:n_horizons

        steps = horizons(l);

        projection_total = ...
            sum(projection_squared_error(j,:,1:steps),'all');

        coefficient_total = ...
            sum(frozen_squared_error_B(j,:,1:steps),'all');

        field_total = sum(field_energy(:,1:steps),'all');

        B_total = sum(reference_energy_B(j,:,1:steps),'all');

        persistence_total = ...
            sum(persistence_squared_error(:,1:steps),'all');

        row = (j-1)*n_horizons+l;

        horizon_values(row,:) = [ ...
            steps, ...
            sqrt(projection_total/field_total), ...
            sqrt((coefficient_total+projection_total)/field_total), ...
            sqrt(persistence_total/field_total), ...
            sqrt(coefficient_total/B_total)];

    end

end

basis = repelem(basis_names,n_horizons);

horizon_table = array2table(horizon_values,'VariableNames', ...
    {'steps','projection_error_Q','frozen_error_Q', ...
    'persistence_error_Q','frozen_error_B'});

horizon_table = addvars(horizon_table,basis,'Before',1)

summary_table = horizon_table(horizon_table.steps == H,:)

% Reproduce the original-basis results from Code 3.
baseline_reproduction_difference = 0;

for l = 1:n_horizons

    row = T.horizon_table.r == r ...
        & T.horizon_table.w == w ...
        & T.horizon_table.steps == horizons(l);

    assert(sum(row) == 1);

    old = T.horizon_table(row,:);

    current = horizon_values(l,2:5);

    reference = [ ...
        old.projection_error_Q, ...
        old.frozen_error_Q, ...
        old.persistence_error_Q, ...
        old.frozen_error_B];

    baseline_reproduction_difference = max( ...
        baseline_reproduction_difference, ...
        max(abs(current-reference)));

end

baseline_reproduction_difference

max_difference = max(svd_difference(:))

assert(baseline_reproduction_difference < 1e-9);

% Save before plotting.
results_file = 'kolmogorov_flow_11_recent_basis_results.mat';

save(results_file, ...
    'data_file','baseline_file','snapshot_file', ...
    'r','w','H','origins','lookback','horizons','basis_names', ...
    'n_fit','n_train','n_test','dt','previously_explored_record', ...
    'reader_fields','snapshot_indices','target_snapshots', ...
    'P_fixed','recent_bases','frozen_operators','frozen_coefficients', ...
    'projection_squared_error','frozen_squared_error_B', ...
    'reference_energy_B','field_energy','persistence_squared_error', ...
    'projection_curve','origin_table','horizon_table','summary_table', ...
    'svd_difference','baseline_reproduction_difference', ...
    'max_difference','-v7.3');

disp('Results saved. Creating MATLAB plots...');

figure

plot(target_snapshots,projection_curve')

xlabel('Snapshot index')
ylabel('Relative projection error')
title(sprintf('Future projection onto %d spatial modes',r))
legend(basis_names,'Location','best')

figure

subplot(2,1,1)

plot(horizons,reshape(horizon_table.projection_error_Q, ...
    n_horizons,n_basis),'o-')

xlabel('Forecast steps')
ylabel('Relative projection error')
title('Projection error pooled across validation origins')
legend(basis_names,'Location','best')

subplot(2,1,2)

plot(horizons,reshape(horizon_table.frozen_error_Q, ...
    n_horizons,n_basis),'o-')

hold on

plot(horizons, ...
    horizon_table.persistence_error_Q(1:n_horizons),'k--')

hold off

xlabel('Forecast steps')
ylabel('Relative field error')
title('Frozen-DMD forecasts')
legend([basis_names;"Field persistence"],'Location','best')

disp('Code 11 finished. Causal basis comparison; validation only.');
disp('Recent bases use observations available at each origin.');
disp('No NN was trained and no test snapshots were evaluated.');