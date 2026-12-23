clear; clc; close all;

source_file = 'kolmogorov_flow_01_svd_results.mat';
assert(isfile(source_file),'Run Kolmogorov Code 1 first.');

r_values = [18;30;38];
w_values = [50 75 100];
horizons = [1 5 10 20];

S = load(source_file,'snapshot_file','U_fit','n_fit','n_train', ...
    'n_test','snapshot_indices','reader_fields','mean_removed','dt', ...
    'previously_explored_record');

P_all = S.U_fit(:,1:max(r_values));
snapshot_file = S.snapshot_file;
n_fit = S.n_fit;
n_train = S.n_train;
n_test = S.n_test;
snapshot_indices = S.snapshot_indices;
reader_fields = S.reader_fields;
mean_removed = S.mean_removed;
dt = S.dt;
previously_explored_record = S.previously_explored_record;
clear S

assert(isequal(reader_fields,[1 3]) && ~mean_removed);
assert(all(w_values >= max(r_values)) && all(w_values < n_fit));

% Four 20-step forecasts cover validation snapshots 321:400.
% Each origin uses observations available at that origin only.
forecast_steps = max(horizons);
origins = n_fit:forecast_steps:n_train-forecast_steps;
assert(~isempty(origins) && all(origins > max(w_values)));

% Read fitting and validation observations only, in small batches.
M = matfile(snapshot_file);
assert(isequal(M.reader_fields,reader_fields) ...
    && isequal(M.snapshot_indices,snapshot_indices));

B_all = zeros(max(r_values),n_train);

for first = 1:50:n_train
    last = min(first+49,n_train);
    Q_batch = M.Q(:,first:last);
    B_all(:,first:last) = P_all'*Q_batch;
end

Q_validation = M.Q(:,n_fit+1:n_train);
Q_origins = M.Q(:,origins);
clear M Q_batch

n_ranks = length(r_values);
n_windows = length(w_values);
n_horizons = length(horizons);
n_cases = n_ranks*n_windows;

% Pool squared errors across origins before taking relative norms.
validation_energy = sum(Q_validation.^2,1);
field_energy = zeros(1,n_horizons);
persistence_squared_error = zeros(1,n_horizons);

for q = 1:length(origins)
    for h = 1:n_horizons
        indices = origins(q)-n_fit+(1:horizons(h));
        field_energy(h) = field_energy(h)+sum(validation_energy(indices));
        difference_Q = Q_origins(:,q)-Q_validation(:,indices);
        persistence_squared_error(h) = persistence_squared_error(h) ...
            +norm(difference_Q,'fro')^2;
    end
end

persistence_Q_errors = sqrt(persistence_squared_error./field_energy);

% Columns: r, w, fitting windows, condition, fit error, spectral radius,
% SVD/least-squares difference, valid case.
window_results = NaN(n_cases,8);

% Columns: r, w, steps, frozen B, persistence B, frozen Q,
% full-field persistence, actual-operator Q diagnostic, projection Q.
forecast_results = NaN(n_cases*n_horizons,9);
A_sequences = cell(n_ranks,n_windows);
row = 0;

for j = 1:n_ranks

    r = r_values(j);
    P = P_all(:,1:r);
    B = B_all(1:r,:);

    residual = Q_validation-P*B(:,n_fit+1:n_train);
    residual_energy = sum(residual.^2,1);
    clear residual

    for l = 1:n_windows

        row = row+1;
        w = w_values(l);
        n_operators = n_train-w;
        n_fitting_operators = n_fit-w;

        A_sequence = zeros(r*r,n_operators);
        window_condition = zeros(1,n_operators);
        fit_error = zeros(1,n_operators);
        spectral_radius = zeros(1,n_operators);
        difference = zeros(1,n_operators);
        valid_case = true;

        for k = 1:n_operators

            X = B(:,k:k+w-1);
            Y = B(:,k+1:k+w);

            [Uk,Sk,Vk] = svd(X,'econ');

            if Sk(r,r) <= max(size(X))*eps(Sk(1,1))
                valid_case = false;
                fprintf('Skipped r = %d, w = %d: window %d has insufficient rank.\n', ...
                    r,w,k);
                break
            end

            % DMD in local SVD coordinates.
            A_local = Uk'*Y*Vk/Sk;

            % Express every operator in the same fitting spatial basis.
            A = Uk*A_local*Uk';
            Acheck = Y/X;

            A_sequence(:,k) = A(:);
            window_condition(k) = Sk(1,1)/Sk(r,r);
            fit_error(k) = norm(Y-A*X,'fro')/norm(Y,'fro');
            spectral_radius(k) = max(abs(eig(A)));
            difference(k) = norm(A-Acheck,'fro');

        end

        window_results(row,[1 2 3 8]) = [r,w,n_fitting_operators,valid_case];
        rows = (row-1)*n_horizons+(1:n_horizons);
        forecast_results(rows,1:3) = ...
            [repmat([r w],n_horizons,1),horizons'];

        if ~valid_case
            continue
        end

        A_sequences{j,l} = A_sequence;
        fitting = 1:n_fitting_operators;
        window_results(row,4:7) = [max(window_condition(fitting)), ...
            max(fit_error(fitting)),max(spectral_radius(fitting)), ...
            max(difference)];

        B_energy = zeros(1,n_horizons);
        frozen_B_error = zeros(1,n_horizons);
        persistence_B_error = zeros(1,n_horizons);
        actual_B_error = zeros(1,n_horizons);
        projection_energy = zeros(1,n_horizons);

        for q = 1:length(origins)

            origin = origins(q);
            index = origin-w;

            % The frozen operator's last observed snapshot is the origin.
            A_frozen = reshape(A_sequence(:,index),r,r);
            b_frozen = B(:,origin);
            b_actual = b_frozen;
            frozen_B = zeros(r,forecast_steps);
            actual_B = zeros(r,forecast_steps);

            for s = 1:forecast_steps
                b_frozen = A_frozen*b_frozen;
                frozen_B(:,s) = b_frozen;

                % Uses future validation data: diagnostic only.
                A_actual = reshape(A_sequence(:,index+s),r,r);
                b_actual = A_actual*b_actual;
                actual_B(:,s) = b_actual;
            end

            for h = 1:n_horizons

                steps = horizons(h);
                reference_B = B(:,origin+(1:steps));
                indices = origin-n_fit+(1:steps);

                B_energy(h) = B_energy(h)+norm(reference_B,'fro')^2;
                frozen_B_error(h) = frozen_B_error(h) ...
                    +norm(frozen_B(:,1:steps)-reference_B,'fro')^2;
                persistence_B_error(h) = persistence_B_error(h) ...
                    +norm(B(:,origin)-reference_B,'fro')^2;
                actual_B_error(h) = actual_B_error(h) ...
                    +norm(actual_B(:,1:steps)-reference_B,'fro')^2;
                projection_energy(h) = projection_energy(h) ...
                    +sum(residual_energy(indices));

            end
        end

        % Orthogonal POD coordinates give:
        % squared field error = squared coefficient error + projection error.
        forecast_results(rows,4:9) = [ ...
            sqrt(frozen_B_error./B_energy)', ...
            sqrt(persistence_B_error./B_energy)', ...
            sqrt((frozen_B_error+projection_energy)./field_energy)', ...
            persistence_Q_errors', ...
            sqrt((actual_B_error+projection_energy)./field_energy)', ...
            sqrt(projection_energy./field_energy)'];

        fprintf('Finished r = %d, w = %d.\n',r,w);

    end
end

window_table = array2table(window_results,'VariableNames', ...
    {'r','w','n_fitting_operators','max_fitting_condition', ...
    'max_fitting_fit_error','max_fitting_abs_eig','max_difference','valid_case'})

horizon_table = array2table(forecast_results,'VariableNames', ...
    {'r','w','steps','frozen_error_B','persistence_error_B', ...
    'frozen_error_Q','persistence_error_Q','actual_operator_error_Q', ...
    'projection_error_Q'});

validation_table = horizon_table(horizon_table.steps == forecast_steps,:)

results_file = 'kolmogorov_flow_03_window_comparison_results.mat';
save(results_file,'source_file','snapshot_file','P_all','B_all', ...
    'r_values','w_values','horizons','origins','forecast_steps', ...
    'A_sequences','window_table','horizon_table','validation_table', ...
    'n_fit','n_train','n_test','snapshot_indices','reader_fields', ...
    'mean_removed','dt','previously_explored_record','-v7.3');

disp('Results saved. Creating MATLAB plots...');

figure
errors = reshape(validation_table.frozen_error_Q,n_windows,n_ranks);
plot(w_values,errors,'o-')
hold on
yline(persistence_Q_errors(end),'--')
hold off
xlabel('Snapshot pairs per window')
ylabel('Relative field error over 20 steps')
legend(["r = "+string(r_values);"Field persistence"])

figure
conditions = reshape(window_table.max_fitting_condition,n_windows,n_ranks);
semilogy(w_values,conditions,'o-')
xlabel('Snapshot pairs per window')
ylabel('Maximum fitting-window condition number')
legend("r = "+string(r_values))

figure
for j = 1:n_ranks
    subplot(n_ranks,1,j)
    selected = horizon_table.r == r_values(j);
    errors = reshape(horizon_table.frozen_error_Q(selected), ...
        n_horizons,n_windows);
    plot(horizons,errors,'o-')
    hold on
    plot(horizons,persistence_Q_errors,'--')
    hold off
    xlabel('Forecast steps')
    ylabel('Relative field error')
    title(sprintf('r = %d',r_values(j)))
    legend(["w = "+string(w_values(:));"Field persistence"])
end

disp('Kolmogorov Code 3 finished. Validation only; no NN training yet.');