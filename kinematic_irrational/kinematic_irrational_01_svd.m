clear; clc; close all;

A1 = 1;
A2 = 1;
omega1 = pi;
omega2 = sqrt(2)*pi;
phi1 = 2;
phi2 = 2;

dt = 0.02;
t = 0:dt:6;

N = 10;
z = (0:N-1)*2*pi/N;
[x,y] = meshgrid(z);

c1 = A1*(cos(omega1*t) + phi1);
c2 = A2*(cos(omega2*t) + phi2);

% Velocity components: u = Psi_y and v = -Psi_x.
g1 = [-sin(x(:)).*sin(y(:));
    -cos(x(:)).*cos(y(:))];

g2 = [-2*sin(3*x(:)).*sin(2*y(:));
    -3*cos(3*x(:)).*cos(2*y(:))];

Q = g1*c1 + g2*c2;

% Keep the final rational-flow settings and snapshot cutoffs.
w = 5;
history_length = 25;

basis_cutoff_time = 3.98;
training_cutoff_time = 4.82;

last_fit_snapshot = round(basis_cutoff_time/dt)+1;
last_train_snapshot = round(training_cutoff_time/dt)+1;

% Counts for the future sliding-window operator sequence.
n_train = last_train_snapshot-w;
n_test = length(t)-last_train_snapshot;
n_fitting_operators = last_fit_snapshot-w;
n_validation = last_train_snapshot-last_fit_snapshot;

% Fit SVD using only the fitting snapshots.
Q_fit = Q(:,1:last_fit_snapshot);

[U,S,V] = svd(Q_fit,'econ');

singular_values = diag(S);
r = rank(Q_fit);

spatial_modes = U(:,1:r);

% Apply this fitted basis to all snapshots.
B = spatial_modes'*Q;
Q_reconstructed = spatial_modes*B;

validation_indices = last_fit_snapshot+1:last_train_snapshot;
test_indices = last_train_snapshot+1:length(t);

size_Q = size(Q)
frequency_ratio = omega2/omega1
n_train
n_test
n_fitting_operators
n_validation
basis_cutoff_time = t(last_fit_snapshot)
training_cutoff_time = t(last_train_snapshot)
window_duration = w*dt
r
first_five = singular_values(1:5)
sigma3_over_sigma2 = singular_values(3)/singular_values(2)
size_B = size(B)

fitting_projection_error = ...
    norm(Q_fit-Q_reconstructed(:,1:last_fit_snapshot),'fro') ...
    /norm(Q_fit,'fro')

validation_projection_error = ...
    norm(Q(:,validation_indices)-Q_reconstructed(:,validation_indices),'fro') ...
    /norm(Q(:,validation_indices),'fro')

test_projection_error = ...
    norm(Q(:,test_indices)-Q_reconstructed(:,test_indices),'fro') ...
    /norm(Q(:,test_indices),'fro')

save('kinematic_irrational_01_svd_results.mat', ...
    'A1','A2','omega1','omega2','phi1','phi2','dt','t','N','x','y', ...
    'g1','g2','c1','c2','Q','w','history_length', ...
    'last_fit_snapshot','last_train_snapshot', ...
    'U','S','V','singular_values','r','spatial_modes','B', ...
    'Q_reconstructed','fitting_projection_error', ...
    'validation_projection_error','test_projection_error');

figure
plot(singular_values)
xlabel('Singular value index')
ylabel('Singular value')
title('Irrational-frequency flow: fitting SVD')

figure
plot(t,[c1;c2]')
xlabel('Time')
ylabel('Prescribed temporal amplitude')
legend('c1','c2')
title('Irrational-frequency temporal amplitudes')

disp('Irrational-flow Code 1 finished.')