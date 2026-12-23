clear; clc; close all;

run('pulsating_flow_01_svd.m');
close all;

Atilde = zeros(1,n_windows);
Acheck = zeros(1,n_windows);
fit_error = zeros(1,n_windows);

for k = 1:n_windows

    X = B(:,k:k+w-1);
    X2 = B(:,k+1:k+w);

    [Uk,Sk,Vk] = svd(X,'econ');

    Ur = Uk(:,1:r);
    Sr = Sk(1:r,1:r);
    Vr = Vk(:,1:r);

    Atilde(k) = Ur'*X2*Vr*inv(Sr);

    Acheck(k) = X2*X'/(X*X');

    fit_error(k) = ...
        norm(X2-Ur*Atilde(k)*Ur'*X,'fro')/norm(X2,'fro');

    if k == n_train

        [W,eigs] = eig(Atilde(k));
        Phi = X2*Vr*inv(Sr)*W;
        mu = diag(eigs);

    end

end

A_train = Atilde(1:n_train);
A_test = Atilde(n_train+1:end);

t_A = t(w+1:end);
t_test = t_A(n_train+1:end);

% Independent amplitude-ratio check for w = 1
A_ratios = a(2:end)./a(1:end-1);

size_Atilde = size(Atilde)
window_duration = w*dt

max_difference = max(abs(Atilde-Acheck))
max_difference_from_ratios = max(abs(Atilde-A_ratios))
max_training_fit_error = max(fit_error(1:n_train))

period_steps = round(T/dt);

period_error = max(abs(A_train(period_steps+1:end) ...
    - A_train(1:end-period_steps)))

eigenvalue_final_training_window = mu

% Diagnostic only: actual future operators use test data
B_actual_operators = zeros(r,n_test);
previous_B = B(:,last_train_snapshot);

for k = 1:n_test

    B_actual_operators(:,k) = A_test(k)*previous_B;
    previous_B = B_actual_operators(:,k);

end

Q_actual_operators = spatial_modes*B_actual_operators;

diagnostic_relative_field_error = ...
    norm(Q(:,test_indices)-Q_actual_operators,'fro') ...
    /norm(Q(:,test_indices),'fro')

% Frozen DMD initialized at the last observed state
b0 = Phi\B(:,last_train_snapshot);

t_DMD = t(last_train_snapshot:end);
temporal = zeros(r,length(t_DMD));

for j = 1:length(t_DMD)

    temporal(:,j) = b0.*mu.^(j-1);

end

B_frozen_DMD = Phi*temporal;
Q_frozen_DMD = spatial_modes*real(B_frozen_DMD);

relative_frozen_DMD_field_error = ...
    norm(Q(:,test_indices)-Q_frozen_DMD(:,2:end),'fro') ...
    /norm(Q(:,test_indices),'fro')

% Operator sequence
figure
plot(t_A,Atilde)
hold on
xline(training_cutoff_time,'--')
hold off
xlabel('Window end time')
ylabel('Atilde')
legend('Reference operators','Training cutoff')
title('Pulsating flow: sliding-window DMD')

% Final training-window spectrum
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

% Compare velocity fields at the final forecast time
% Shared color limits preserve amplitude differences
color_limit = max(abs([Q(:,end); Q_frozen_DMD(:,end)]));

figure

subplot(2,2,1)
imagesc(x(1,:),y(:,1),reshape(Q(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original u at t = 6')

subplot(2,2,2)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(1:n_space,end),size(x)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD u at t = 6')

subplot(2,2,3)
imagesc(x(1,:),y(:,1),reshape(Q(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Original v at t = 6')

subplot(2,2,4)
imagesc(x(1,:),y(:,1),reshape(Q_frozen_DMD(n_space+1:end,end),size(y)))
axis xy
axis equal tight
caxis([-color_limit,color_limit])
colorbar
title('Frozen DMD v at t = 6')