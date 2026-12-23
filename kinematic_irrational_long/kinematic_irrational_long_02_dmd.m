clear; clc; close all;

source_file = 'kinematic_irrational_long_01_svd_results.mat';
assert(isfile(source_file),'Run long-record Code 1 first.');
load(source_file);

assert(r == 2,'This block expects rank 2.');

first_end = w+1;
n_windows = size(B,2)-w;

Atilde = zeros(r,r,n_windows);
Acheck = zeros(r,r,n_windows);
eigenvalues = zeros(r,n_windows);

difference = zeros(1,n_windows);
window_condition = zeros(1,n_windows);
fit_error = zeros(1,n_windows);

for k = 1:n_windows

    X = B(:,k:k+w-1);
    Y = B(:,k+1:k+w);

    [Uk,Sk,Vk] = svd(X,'econ');

    Ur = Uk(:,1:r);
    Sr = Sk(1:r,1:r);
    Vr = Vk(:,1:r);

    assert(Sr(r,r) > max(size(X))*eps(Sr(1,1)), ...
        'Window %d does not have numerical rank %d.',k,r);

    % DMD in this window's local SVD coordinates.
    A_local = Ur'*Y*Vr/Sr;

    % Express every operator in the fixed basis from Code 1.
    Atilde(:,:,k) = Ur*A_local*Ur';

    % Direct least-squares check in the same coordinates.
    Acheck(:,:,k) = Y/X;

    eigenvalues(:,k) = eig(Atilde(:,:,k));

    difference(k) = ...
        norm(Atilde(:,:,k)-Acheck(:,:,k),'fro');

    window_condition(k) = Sr(1,1)/Sr(r,r);

    fit_error(k) = ...
        norm(Y-Atilde(:,:,k)*X,'fro')/norm(Y,'fro');

end

% Each column contains [A11; A21; A12; A22].
A_sequence = reshape(Atilde,r*r,n_windows);

A_fit = A_sequence(:,1:n_fitting_operators);

A_validation = ...
    A_sequence(:,n_fitting_operators+1:n_train);

A_train = A_sequence(:,1:n_train);
A_test = A_sequence(:,n_train+1:end);

t_A = t(w+1:end);
t_test = t_A(n_train+1:end);

size_Atilde = size(Atilde)
size_A_train = size(A_train)
size_A_test = size(A_test)

max_difference = max(difference)

max_fitting_window_condition = ...
    max(window_condition(1:n_fitting_operators))

max_training_window_condition = ...
    max(window_condition(1:n_train))

max_fitting_fit_error = ...
    max(fit_error(1:n_fitting_operators))

max_training_fit_error = ...
    max(fit_error(1:n_train))

eigenvalues_final_training_window = eigenvalues(:,n_train)

% Validation baselines.
% Test forecast metrics are evaluated after NN selection.
n_origins = length(validation_origins);

origin_time = t(validation_origins)';
steps = validation_horizons(:);

frozen_operator_RMSE = zeros(n_origins,1);
frozen_spectrum_RMSE = zeros(n_origins,1);

frozen_field_error = zeros(n_origins,1);
persistence_field_error = zeros(n_origins,1);
actual_operator_field_error = zeros(n_origins,1);

for q = 1:n_origins

    origin = validation_origins(q);
    index = origin-first_end+1;
    horizon = steps(q);

    assert(origin+horizon <= last_train_snapshot);

    reference_A = A_sequence(:,index+1:index+horizon);
    reference_Q = Q(:,origin+1:origin+horizon);

    frozen_A = repmat(A_sequence(:,index),1,horizon);

    operator_difference = frozen_A-reference_A;

    frozen_operator_RMSE(q) = ...
        sqrt(mean(operator_difference(:).^2));

    frozen_spectrum_RMSE(q) = ...
        spectrumRMSE(frozen_A,reference_A);

    frozen_Q = ...
        advanceFlow(frozen_A,B(:,origin),spatial_modes);

    persistence_Q = repmat(Q(:,origin),1,horizon);

    % Actual validation operators: diagnostic only.
    actual_Q = ...
        advanceFlow(reference_A,B(:,origin),spatial_modes);

    frozen_field_error(q) = ...
        norm(frozen_Q-reference_Q,'fro')/norm(reference_Q,'fro');

    persistence_field_error(q) = ...
        norm(persistence_Q-reference_Q,'fro')/norm(reference_Q,'fro');

    actual_operator_field_error(q) = ...
        norm(actual_Q-reference_Q,'fro')/norm(reference_Q,'fro');

end

validation_baseline_table = table(origin_time,steps, ...
    frozen_operator_RMSE,frozen_spectrum_RMSE, ...
    frozen_field_error,persistence_field_error, ...
    actual_operator_field_error)

mean_validation_frozen_field_error = ...
    mean(frozen_field_error)

mean_validation_persistence_field_error = ...
    mean(persistence_field_error)

mean_validation_actual_operator_field_error = ...
    mean(actual_operator_field_error)

basis_cutoff_time = t(last_fit_snapshot);
training_cutoff_time = t(last_train_snapshot);

save('kinematic_irrational_long_02_dmd_results.mat', ...
    'source_file','Atilde','Acheck','A_sequence','eigenvalues', ...
    'A_fit','A_validation','A_train','A_test', ...
    'Q','B','spatial_modes','r','w','history_length','forecast_horizon', ...
    'dt','t','t_A','t_test','x','y','omega1','omega2', ...
    'first_end','n_windows','n_train','n_test', ...
    'n_fitting_operators','n_validation','n_clean_fitting_sequences', ...
    'last_fit_snapshot','last_train_snapshot', ...
    'validation_origins','validation_horizons','test_origins', ...
    'difference','window_condition','fit_error', ...
    'validation_baseline_table','basis_cutoff_time','training_cutoff_time');

% Fitting and validation operators.
figure

for i = 1:r
    for j = 1:r

        subplot(r,r,(i-1)*r+j)

        plot(t_A(1:n_train),squeeze(Atilde(i,j,1:n_train)))

        hold on
        xline(basis_cutoff_time,':')
        hold off

        xlabel('Window end time')
        ylabel(sprintf('Atilde(%d,%d)',i,j))

    end
end

% Spectrum at the final observed training/validation window.
figure

theta = linspace(0,2*pi,101);

plot(cos(theta),sin(theta),'--')

hold on
plot(real(eigenvalues_final_training_window), ...
    imag(eigenvalues_final_training_window),'o')
hold off

axis equal

xlabel('Real part')
ylabel('Imaginary part')
legend('Unit circle','DMD eigenvalues')
title('Spectrum at the final training/validation window')

% Spectral statistics do not depend on eigenvalue ordering.
spectral_radius = ...
    max(abs(eigenvalues(:,1:n_train)),[],1);

max_abs_imaginary_part = ...
    max(abs(imag(eigenvalues(:,1:n_train))),[],1);

figure

subplot(2,1,1)

plot(t_A(1:n_train),spectral_radius)

hold on
xline(basis_cutoff_time,':')
hold off

xlabel('Window end time')
ylabel('Spectral radius')

subplot(2,1,2)

plot(t_A(1:n_train),max_abs_imaginary_part)

hold on
xline(basis_cutoff_time,':')
hold off

xlabel('Window end time')
ylabel('Maximum absolute imaginary part')

disp('Long-record Code 2 finished.')


function Q_prediction = advanceFlow(matrices,state,P)

    coefficients = zeros(2,size(matrices,2));

    for h = 1:size(matrices,2)

        state = reshape(matrices(:,h),2,2)*state;
        coefficients(:,h) = state;

    end

    Q_prediction = P*coefficients;

end


function value = spectrumRMSE(prediction,reference)

    total = 0;

    for h = 1:size(reference,2)

        a = eig(reshape(prediction(:,h),2,2));
        b = eig(reshape(reference(:,h),2,2));

        % Match unordered eigenvalue sets at each time.
        total = total+min( ...
            sum(abs(a-b).^2), ...
            sum(abs(a-flipud(b)).^2));

    end

    value = sqrt(total/(2*size(reference,2)));

end