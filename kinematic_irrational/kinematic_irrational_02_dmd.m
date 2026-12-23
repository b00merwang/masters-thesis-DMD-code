clear; clc; close all;

source_file = 'kinematic_irrational_01_svd_results.mat';
assert(isfile(source_file),'Run irrational-flow Code 1 first.');
load(source_file);

n_windows = size(B,2)-w;
first_end = w+1;

n_train = last_train_snapshot-w;
n_fitting_operators = last_fit_snapshot-w;
n_validation = n_train-n_fitting_operators;
n_test = n_windows-n_train;

Atilde = zeros(r,r,n_windows);
Acheck = zeros(r,r,n_windows);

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

    % DMD in the local SVD coordinates.
    A_local = Ur'*Y*Vr/Sr;

    % Express every matrix in the spatial basis from Code 1.
    Atilde(:,:,k) = Ur*A_local*Ur';

    % Direct least-squares check in that same basis.
    Acheck(:,:,k) = Y/X;

    difference(k) = norm(Atilde(:,:,k)-Acheck(:,:,k),'fro');

    window_condition(k) = Sr(1,1)/Sr(r,r);

    fit_error(k) = ...
        norm(Y-Atilde(:,:,k)*X,'fro')/norm(Y,'fro');

    if k == n_train
        [W,E] = eig(A_local);
        Phi = Y*Vr/Sr*W;
        mu = diag(E);
    end

end

% Each column contains [A11; A21; A12; A22].
A_sequence = reshape(Atilde,r*r,n_windows);

A_fit = A_sequence(:,1:n_fitting_operators);
A_validation = A_sequence(:,n_fitting_operators+1:n_train);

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

max_fitting_fit_error = max(fit_error(1:n_fitting_operators))
max_training_fit_error = max(fit_error(1:n_train))

eigenvalues_final_training_window = mu

% Compare operators separated by the first oscillator's period.
% The full irrational-frequency flow has no shared period.
shift_steps = round((2*pi/omega1)/dt);

shift_difference = A_fit(:,shift_steps+1:end) ...
    - A_fit(:,1:end-shift_steps);

change_after_T1 = max(abs(shift_difference(:)))

% Forecast using actual future operators: diagnostic only.
% These operators use future data and are not predictions.
B_test_initial = B(:,last_train_snapshot);

B_actual_operators = zeros(r,n_test);
B_frozen_DMD = zeros(r,n_test);

previous_actual = B_test_initial;
previous_frozen = B_test_initial;

A_frozen = Atilde(:,:,n_train);

for k = 1:n_test

    previous_actual = Atilde(:,:,n_train+k)*previous_actual;
    B_actual_operators(:,k) = previous_actual;

    previous_frozen = A_frozen*previous_frozen;
    B_frozen_DMD(:,k) = previous_frozen;

end

test_indices = last_train_snapshot+1:length(t);

Q_test = Q(:,test_indices);

Q_actual_operators = spatial_modes*B_actual_operators;
Q_frozen_DMD = spatial_modes*B_frozen_DMD;

Q_persistence = repmat(Q(:,last_train_snapshot),1,n_test);

diagnostic_relative_field_error = ...
    norm(Q_actual_operators-Q_test,'fro')/norm(Q_test,'fro')

relative_frozen_DMD_field_error = ...
    norm(Q_frozen_DMD-Q_test,'fro')/norm(Q_test,'fro')

relative_field_persistence_error = ...
    norm(Q_persistence-Q_test,'fro')/norm(Q_test,'fro')

basis_cutoff_time = t(last_fit_snapshot);
training_cutoff_time = t(last_train_snapshot);

save('kinematic_irrational_02_dmd_results.mat', ...
    'source_file','Atilde','Acheck','A_sequence','A_fit', ...
    'A_validation','A_train','A_test','Q','B','spatial_modes', ...
    'r','w','history_length','dt','t','t_A','t_test', ...
    'n_windows','first_end','n_train','n_fitting_operators', ...
    'n_validation','n_test','last_fit_snapshot','last_train_snapshot', ...
    'difference','window_condition','fit_error','mu','Phi', ...
    'Q_test','B_test_initial','Q_actual_operators','Q_frozen_DMD', ...
    'Q_persistence','diagnostic_relative_field_error', ...
    'relative_frozen_DMD_field_error','relative_field_persistence_error', ...
    'change_after_T1','basis_cutoff_time','training_cutoff_time', ...
    'x','y','omega1','omega2');

% Plot the four operator entries.
figure

for i = 1:r
    for j = 1:r

        subplot(r,r,(i-1)*r+j)

        plot(t_A,squeeze(Atilde(i,j,:)))
        hold on
        xline(basis_cutoff_time,':')
        xline(training_cutoff_time,'--')
        hold off

        xlabel('Window end time')
        ylabel(sprintf('Atilde(%d,%d)',i,j))

    end
end

% Plot the final training-window eigenvalues.
figure

theta = linspace(0,2*pi,101);

plot(cos(theta),sin(theta),'--')
hold on
plot(real(mu),imag(mu),'o')
hold off

axis equal
xlabel('Real part')
ylabel('Imaginary part')
legend('Unit circle','DMD eigenvalues')
title('Final training-window DMD spectrum')

% Compare original and frozen-DMD velocity fields.
n_space = numel(x);

color_limit = max(abs([Q_test(:,end);Q_frozen_DMD(:,end)]));

figure

subplot(2,2,1)
imagesc(x(1,:),y(:,1),reshape(Q_test(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original u at final time')

subplot(2,2,2)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD u at final time')

subplot(2,2,3)
imagesc(x(1,:),y(:,1),reshape(Q_test(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original v at final time')

subplot(2,2,4)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD v at final time')

disp('Irrational-flow Code 2 finished.')