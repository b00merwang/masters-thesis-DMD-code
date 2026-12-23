clear; clc; close all;

run('kinematic_flow_01_svd.m');
close all;

Atilde = zeros(r,r,n_windows);
Acheck = zeros(r,r,n_windows);
fit_error = zeros(1,n_windows);
window_condition = zeros(1,n_windows);
difference = zeros(1,n_windows);

for k = 1:n_windows

    X = B(:,k:k+w-1);
    X2 = B(:,k+1:k+w);

    [Uk,Sk,Vk] = svd(X,'econ');

    Ur = Uk(:,1:r);
    Sr = Sk(1:r,1:r);
    Vr = Vk(:,1:r);

    assert(Sr(r,r) > max(size(X))*eps(Sr(1,1)), ...
        'Window %d does not have numerical rank %d.',k,r);

    % DMD in the window's SVD coordinates
    A_local = Ur'*X2*Vr*inv(Sr);

    % Express every operator in the same fitted POD coordinates
    Atilde(:,:,k) = Ur*A_local*Ur';

    % Independent least-squares calculation
    Acheck(:,:,k) = X2/X;

    difference(k) = norm(Atilde(:,:,k)-Acheck(:,:,k),'fro');

    window_condition(k) = Sr(1,1)/Sr(r,r);

    fit_error(k) = ...
        norm(X2-Atilde(:,:,k)*X,'fro')/norm(X2,'fro');

    if k == n_train

        [W,E] = eig(A_local);
        Phi = X2*Vr*inv(Sr)*W;
        mu = diag(E);

    end

end

% Each column contains one matrix: [A11; A21; A12; A22]
A_sequence = reshape(Atilde,r*r,n_windows);

A_train = A_sequence(:,1:n_train);
A_test = A_sequence(:,n_train+1:end);

t_A = t(w+1:end);
t_test = t_A(n_train+1:end);

size_Atilde = size(Atilde)
size_A_train = size(A_train)

max_difference = max(difference)

max_training_window_condition = ...
    max(window_condition(1:n_train))

max_training_fit_error = max(fit_error(1:n_train))

% This rational-frequency flow has period 2
period_steps = round((2*pi/omega1)/dt);

period_difference = A_train(:,period_steps+1:end) ...
    - A_train(:,1:end-period_steps);

period_error = max(abs(period_difference(:)))

eigenvalues_final_training_window = mu

% Diagnostic only: actual future operators use held-out data
B_actual_operators = zeros(r,n_test);
previous_B = B(:,last_train_snapshot);

for k = 1:n_test

    A_current = reshape(A_test(:,k),r,r);

    B_actual_operators(:,k) = A_current*previous_B;

    previous_B = B_actual_operators(:,k);

end

Q_test = Q(:,test_indices);

Q_actual_operators = spatial_modes*B_actual_operators;

diagnostic_relative_field_error = ...
    norm(Q_actual_operators-Q_test,'fro')/norm(Q_test,'fro')

% Freeze the final training-window DMD model
b0 = Phi\B(:,last_train_snapshot);

t_DMD = t(last_train_snapshot:end);
temporal = zeros(r,length(t_DMD));

for j = 1:length(t_DMD)

    temporal(:,j) = b0.*mu.^(j-1);

end

B_frozen_DMD = Phi*temporal;
Q_frozen_DMD = spatial_modes*real(B_frozen_DMD);

relative_frozen_DMD_field_error = ...
    norm(Q_frozen_DMD(:,2:end)-Q_test,'fro')/norm(Q_test,'fro')

% Field persistence holds the last observed field constant
Q_persistence = Q(:,last_train_snapshot)*ones(1,n_test);

relative_field_persistence_error = ...
    norm(Q_persistence-Q_test,'fro')/norm(Q_test,'fro')

% Plot all four operator entries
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

        legend('Reference operators', ...
            'Fitting cutoff','Training cutoff')

    end
end

% Spectrum of the final training-window operator
figure

theta = (0:100)*2*pi/100;

plot(cos(theta),sin(theta),'k--')
hold on
scatter(real(mu),imag(mu),36,'k','o')
hold off

axis equal
grid on
xlabel('Real part')
ylabel('Imaginary part')
title('DMD spectrum: final training window')

% Final velocity fields with shared color limits
color_limit = max(abs([Q_test(:,end); Q_frozen_DMD(:,end)]));

figure

subplot(2,2,1)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_test(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original u at t = 6')

subplot(2,2,2)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_frozen_DMD(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD u at t = 6')

subplot(2,2,3)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_test(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original v at t = 6')

subplot(2,2,4)
imagesc(x(1,:),y(:,1), ...
    reshape(Q_frozen_DMD(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD v at t = 6')