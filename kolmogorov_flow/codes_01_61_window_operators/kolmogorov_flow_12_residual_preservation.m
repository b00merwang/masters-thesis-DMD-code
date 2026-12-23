clear; clc; close all;

source_file = 'kolmogorov_flow_11_recent_basis_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 11 first.');

S = load(source_file,'snapshot_file','P_fixed','recent_bases', ...
    'frozen_operators','frozen_coefficients','basis_names', ...
    'r','w','H','origins','horizons','lookback', ...
    'n_fit','n_train','n_test','reader_fields','snapshot_indices', ...
    'dt','previously_explored_record','horizon_table');

snapshot_file = S.snapshot_file;
basis_names = S.basis_names;

r = S.r;
w = S.w;
H = S.H;

origins = S.origins(:)';
horizons = S.horizons(:)';
lookback = S.lookback;

n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;

reader_fields = S.reader_fields;
snapshot_indices = S.snapshot_indices;

dt = S.dt;
previously_explored_record = S.previously_explored_record;

n_origins = length(origins);
n_basis = length(basis_names);
n_horizons = length(horizons);

assert(n_basis == 2 && isequal(reader_fields,[1 3]));
assert(all(origins >= n_fit) && all(origins+H <= n_train));

assert(isequal(sort(reshape(origins(:)+(1:H),1,[])), ...
    n_fit+1:n_train));

standard_squared_error = zeros(n_basis,n_origins,H);
preserved_squared_error = zeros(n_basis,n_origins,H);

projection_squared_error = zeros(n_basis,n_origins,H);
unresolved_change_squared_error = zeros(n_basis,n_origins,H);

field_energy = zeros(n_origins,H);
persistence_squared_error = zeros(n_origins,H);

origin_values = zeros(n_basis*n_origins,6);

forecast_reproduction_difference = 0;
error_decomposition_difference = 0;

M = matfile(snapshot_file);

assert(isequal(M.reader_fields,reader_fields) ...
    && isequal(M.snapshot_indices,snapshot_indices));

disp('Comparing ordinary and residual-preserving reconstruction...');

for q = 1:n_origins

    origin = origins(q);

    q0 = M.Q(:,origin);
    Q_future = M.Q(:,origin+1:origin+H);

    assert(all(isfinite(q0)) && all(isfinite(Q_future(:))));

    field_energy(q,:) = sum(Q_future.^2,1);

    field_change = Q_future-q0;
    persistence_squared_error(q,:) = sum(field_change.^2,1);

    for j = 1:n_basis

        if j == 1
            P = S.P_fixed;
        else
            P = S.recent_bases{q};
        end

        assert(size(P,2) == r);
        assert(norm(P'*P-eye(r),'fro') < 1e-9);

        b0 = P'*q0;

        % Reuse the saved operator and reduced forecast.
        B_forecast = S.frozen_coefficients(:,:,q,j);
        A_frozen = S.frozen_operators(:,:,q,j);

        % Check the saved reduced forecast.
        b = b0;
        B_check = zeros(r,H);

        for step = 1:H

            b = A_frozen*b;
            B_check(:,step) = b;

        end

        forecast_reproduction_difference = max( ...
            forecast_reproduction_difference, ...
            norm(B_check-B_forecast,'fro') ...
                /max(1,norm(B_forecast,'fro')));

        % Future coefficients are used only for evaluation.
        B_future = P'*Q_future;

        coefficient_error = sum((B_forecast-B_future).^2,1);

        % Ordinary reconstruction is P*B_forecast.
        residual = Q_future-P*B_future;
        projection_energy = sum(residual.^2,1);

        % Preserve the observed residual q0-P*b0.
        Q_preserved = q0+P*(B_forecast-b0);

        % Representation diagnostic with exact future coefficients.
        % This measures changes outside the retained spatial basis.
        unresolved_change = field_change-P*(B_future-b0);

        unresolved_change_energy = sum(unresolved_change.^2,1);

        ordinary_energy = coefficient_error+projection_energy;

        preserved_energy = ...
            coefficient_error+unresolved_change_energy;

        % Check against direct full-field errors.
        direct_ordinary = sum((Q_future-P*B_forecast).^2,1);

        direct_preserved = sum((Q_future-Q_preserved).^2,1);

        persistence_decomposition = ...
            sum((B_future-b0).^2,1)+unresolved_change_energy;

        difference = [ ...
            direct_ordinary-ordinary_energy, ...
            direct_preserved-preserved_energy, ...
            persistence_squared_error(q,:)-persistence_decomposition];

        error_decomposition_difference = max( ...
            error_decomposition_difference, ...
            max(abs(difference))/sum(field_energy(q,:)));

        standard_squared_error(j,q,:) = ...
            reshape(ordinary_energy,1,1,H);

        preserved_squared_error(j,q,:) = ...
            reshape(preserved_energy,1,1,H);

        projection_squared_error(j,q,:) = ...
            reshape(projection_energy,1,1,H);

        unresolved_change_squared_error(j,q,:) = ...
            reshape(unresolved_change_energy,1,1,H);

        row = (j-1)*n_origins+q;

        origin_values(row,:) = [ ...
            origin, ...
            sqrt(sum(ordinary_energy)/sum(field_energy(q,:))), ...
            sqrt(sum(preserved_energy)/sum(field_energy(q,:))), ...
            sqrt(sum(persistence_squared_error(q,:)) ...
                /sum(field_energy(q,:))), ...
            sqrt(sum(projection_energy)/sum(field_energy(q,:))), ...
            sqrt(sum(unresolved_change_energy) ...
                /sum(field_energy(q,:)))];

    end

    fprintf('Finished validation origin %d of %d (snapshot %d).\n', ...
        q,n_origins,origin);

end

clear M q0 Q_future field_change P residual Q_preserved unresolved_change

basis = repelem(basis_names,n_origins);

origin_table = array2table(origin_values,'VariableNames', ...
    {'origin_snapshot','standard_error_Q','preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q', ...
    'unresolved_change_error_Q'});

origin_table = addvars(origin_table,basis,'Before',1)

% Pool squared errors across origins before taking relative norms.
horizon_values = zeros(n_basis*n_horizons,6);

for j = 1:n_basis

    for l = 1:n_horizons

        steps = horizons(l);
        total_energy = sum(field_energy(:,1:steps),'all');

        row = (j-1)*n_horizons+l;

        horizon_values(row,:) = [ ...
            steps, ...
            sqrt(sum(standard_squared_error(j,:,1:steps),'all') ...
                /total_energy), ...
            sqrt(sum(preserved_squared_error(j,:,1:steps),'all') ...
                /total_energy), ...
            sqrt(sum(persistence_squared_error(:,1:steps),'all') ...
                /total_energy), ...
            sqrt(sum(projection_squared_error(j,:,1:steps),'all') ...
                /total_energy), ...
            sqrt(sum(unresolved_change_squared_error(j,:,1:steps),'all') ...
                /total_energy)];

    end

end

basis = repelem(basis_names,n_horizons);

horizon_table = array2table(horizon_values,'VariableNames', ...
    {'steps','standard_error_Q','preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q', ...
    'unresolved_change_error_Q'});

horizon_table = addvars(horizon_table,basis,'Before',1)

summary_table = horizon_table(horizon_table.steps == H,:)

% Ordinary reconstruction should reproduce Code 11.
baseline_reproduction_difference = 0;

for j = 1:n_basis

    for l = 1:n_horizons

        old_row = S.horizon_table.basis == basis_names(j) ...
            & S.horizon_table.steps == horizons(l);

        assert(sum(old_row) == 1);

        old = S.horizon_table(old_row,:);
        row = (j-1)*n_horizons+l;

        current = horizon_values(row,[2 4 5]);

        reference = [ ...
            old.frozen_error_Q, ...
            old.persistence_error_Q, ...
            old.projection_error_Q];

        baseline_reproduction_difference = max( ...
            baseline_reproduction_difference, ...
            max(abs(current-reference)));

    end

end

baseline_reproduction_difference
forecast_reproduction_difference
error_decomposition_difference

assert(baseline_reproduction_difference < 1e-9);
assert(forecast_reproduction_difference < 1e-9);
assert(error_decomposition_difference < 1e-9);

% Save before plotting.
results_file = 'kolmogorov_flow_12_residual_preservation_results.mat';

save(results_file, ...
    'source_file','snapshot_file','basis_names', ...
    'r','w','H','origins','horizons','lookback', ...
    'n_fit','n_train','n_test','reader_fields','snapshot_indices', ...
    'dt','previously_explored_record','standard_squared_error', ...
    'preserved_squared_error','projection_squared_error', ...
    'unresolved_change_squared_error','field_energy', ...
    'persistence_squared_error','origin_table','horizon_table', ...
    'summary_table','baseline_reproduction_difference', ...
    'forecast_reproduction_difference','error_decomposition_difference');

disp('Results saved. Creating MATLAB plots...');

figure

for j = 1:n_basis

    rows = (j-1)*n_horizons+(1:n_horizons);

    subplot(n_basis,1,j)

    plot(horizons,[ ...
        horizon_table.standard_error_Q(rows), ...
        horizon_table.preserved_error_Q(rows), ...
        horizon_table.persistence_error_Q(rows)],'o-')

    xlabel('Forecast steps')
    ylabel('Relative field error')
    title(basis_names(j)+" basis")

    legend('Ordinary reconstruction','Preserved residual', ...
        'Field persistence','Location','best')

end

figure

for j = 1:n_basis

    rows = (j-1)*n_horizons+(1:n_horizons);

    subplot(n_basis,1,j)

    plot(horizons,[ ...
        horizon_table.projection_error_Q(rows), ...
        horizon_table.unresolved_change_error_Q(rows), ...
        horizon_table.persistence_error_Q(rows)],'o-')

    xlabel('Forecast steps')
    ylabel('Relative error')
    title(basis_names(j)+": representation diagnostics")

    legend('Ordinary projection','Unresolved change', ...
        'Field persistence','Location','best')

end

disp('Code 12 finished. Validation only; no retraining.');
disp('The operators, reduced forecasts, and spectra are unchanged.');
disp('Unresolved change uses measured future coefficients: diagnostic only.');