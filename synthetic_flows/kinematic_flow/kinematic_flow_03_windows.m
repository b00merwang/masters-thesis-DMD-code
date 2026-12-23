clear; clc; close all;

run('kinematic_flow_01_svd.m');
close all;

w_values = [2 5 10 25];

% Keep the spatial basis and time cutoffs fixed.
% Generate operators only through the end of validation.
B_available = B(:,1:last_train_snapshot);
Q_validation = Q(:,validation_indices);
t_validation = t(validation_indices);
n_validation = length(validation_indices);

% Compare fitting statistics at the same window-end times.
common_fit_ends = max(w_values)+1:last_fit_snapshot;

results = zeros(length(w_values),10);

actual_error_curves = zeros(n_validation,length(w_values));
frozen_error_curves = zeros(n_validation,length(w_values));

validation_norm = norm(Q_validation,'fro');
pointwise_norm = sqrt(sum(Q_validation.^2,1));

Q_persistence = Q(:,last_fit_snapshot)*ones(1,n_validation);

val_persistence_error = ...
    norm(Q_persistence-Q_validation,'fro')/validation_norm;

persistence_curve = ...
    sqrt(sum((Q_persistence-Q_validation).^2,1))./pointwise_norm;

validation_origin_time = t(last_fit_snapshot)
validation_end_time = t(last_train_snapshot)
n_validation

for j = 1:length(w_values)

    w_current = w_values(j);

    n_available = last_train_snapshot-w_current;
    last_fitting_operator = last_fit_snapshot-w_current;

    A_current = zeros(r,r,n_available);

    window_condition = zeros(1,n_available);
    fit_error = zeros(1,n_available);
    difference = zeros(1,n_available);

    for k = 1:n_available

        X = B_available(:,k:k+w_current-1);
        X2 = B_available(:,k+1:k+w_current);

        [Uk,Sk,Vk] = svd(X,'econ');

        Ur = Uk(:,1:r);
        Sr = Sk(1:r,1:r);
        Vr = Vk(:,1:r);

        assert(Sr(r,r) > max(size(X))*eps(Sr(1,1)), ...
            'w = %d, window %d does not have rank %d.', ...
            w_current,k,r);

        A_local = Ur'*X2*Vr*inv(Sr);

        % Same POD coordinates for every operator.
        A_current(:,:,k) = Ur*A_local*Ur';

        A_check = X2/X;

        difference(k) = norm(A_current(:,:,k)-A_check,'fro');

        window_condition(k) = Sr(1,1)/Sr(r,r);

        fit_error(k) = ...
            norm(X2-A_current(:,:,k)*X,'fro')/norm(X2,'fro');

    end

    % A window ending at snapshot s has operator index s-w_current.
    fit_windows = common_fit_ends-w_current;

    common_windows = ...
        (max(w_values)+1:last_train_snapshot)-w_current;

    operator_norm = zeros(1,length(fit_windows));
    operator_change = zeros(1,length(fit_windows)-1);

    for k = 1:length(fit_windows)

        index = fit_windows(k);

        operator_norm(k) = norm(A_current(:,:,index),'fro');

        if k > 1

            previous_index = fit_windows(k-1);

            operator_change(k-1) = ...
                norm(A_current(:,:,index) ...
                - A_current(:,:,previous_index),'fro');

        end

    end

    % Diagnostic using actual validation operators.
    % These operators use validation data.
    B_actual = zeros(r,n_validation);
    previous_B = B(:,last_fit_snapshot);

    for h = 1:n_validation

        index = last_fitting_operator+h;

        B_actual(:,h) = A_current(:,:,index)*previous_B;

        previous_B = B_actual(:,h);

    end

    Q_actual = spatial_modes*B_actual;

    % Forecast using only the final fitting-window operator.
    A_frozen = A_current(:,:,last_fitting_operator);

    B_frozen = zeros(r,n_validation);
    previous_B = B(:,last_fit_snapshot);

    for h = 1:n_validation

        B_frozen(:,h) = A_frozen*previous_B;

        previous_B = B_frozen(:,h);

    end

    Q_frozen = spatial_modes*B_frozen;

    actual_error = Q_actual-Q_validation;
    frozen_error = Q_frozen-Q_validation;

    actual_error_curves(:,j) = ...
        (sqrt(sum(actual_error.^2,1))./pointwise_norm)';

    frozen_error_curves(:,j) = ...
        (sqrt(sum(frozen_error.^2,1))./pointwise_norm)';

    results(j,:) = [w_current,w_current*dt, ...
        max(window_condition(fit_windows)), ...
        max(fit_error(fit_windows)), ...
        max(operator_norm), ...
        max(operator_change), ...
        norm(actual_error,'fro')/validation_norm, ...
        norm(frozen_error,'fro')/validation_norm, ...
        val_persistence_error, ...
        max(difference(common_windows))];

    fprintf('w = %d: %d fitting-prefix operators, %d validation targets.\n', ...
        w_current,last_fitting_operator,n_validation);

end

results_table = array2table(results,'VariableNames', ...
    {'w','window_duration','max_fitting_condition', ...
    'max_fitting_fit_error','max_operator_norm','max_operator_change', ...
    'val_actual_operator_error','val_frozen_error', ...
    'val_persistence_error','max_difference'})

% Field errors over the same validation times.
figure

subplot(2,1,1)
plot(t_validation,actual_error_curves)
hold on
plot(t_validation,persistence_curve,'k--')
hold off
xlabel('Time')
ylabel('Relative field error at each time')
title('Actual validation operators: diagnostic')
legend('w = 2','w = 5','w = 10','w = 25','Field persistence')

subplot(2,1,2)
plot(t_validation,frozen_error_curves)
hold on
plot(t_validation,persistence_curve,'k--')
hold off
xlabel('Time')
ylabel('Relative field error at each time')
title('Frozen DMD forecasts from the fitting cutoff')
legend('w = 2','w = 5','w = 10','w = 25','Field persistence')

% Conditioning and matrix variation during fitting.
figure

subplot(2,1,1)
semilogy(w_values,results(:,3),'o-')
xlabel('Snapshot pairs per window')
ylabel('Maximum condition number')
title('Conditioning of fitting windows')

subplot(2,1,2)
plot(w_values,results(:,5:6),'o-')
xlabel('Snapshot pairs per window')
ylabel('Frobenius norm')
legend('Maximum operator norm','Maximum change between operators')
title('Size and variation of fitting operators')