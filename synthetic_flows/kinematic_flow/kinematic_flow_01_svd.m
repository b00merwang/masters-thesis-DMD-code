clear; clc; close all;

% Original kinematic flow: rational frequency ratio
A1 = 1;
A2 = 1;
omega1 = pi;
omega2 = 2*pi;
phi1 = 2;
phi2 = 2;

dt = 0.02;
t = 0:dt:6;

N = 10;
z = (0:N-1)*2*pi/N;
[x,y] = meshgrid(z);

c1 = A1*(cos(omega1*t) + phi1);
c2 = A2*(cos(omega2*t) + phi2);

% Velocity components: u = Psi_y and v = -Psi_x
g1 = [-sin(x(:)).*sin(y(:));
    -cos(x(:)).*cos(y(:))];

g2 = [-2*sin(3*x(:)).*sin(2*y(:));
    -3*cos(3*x(:)).*cos(2*y(:))];

Q = g1*c1 + g2*c2;

% Prepare the chronological split for operator learning.
% Rank-2 DMD needs more than one independent input column.
w = 10;
history_length = 25;
n_windows = length(t)-w;
n_train = floor(0.8*n_windows);
n_test = n_windows-n_train;
last_train_snapshot = n_train+w;

% Reserve the final 20 percent of training examples for validation.
n_examples = n_train-history_length;
n_fit = floor(0.8*n_examples);
n_validation = n_examples-n_fit;

last_fit_operator = history_length+n_fit;
last_fit_snapshot = last_fit_operator+w;

% Fit the spatial basis using only the inner fitting snapshots.
Q_fit = Q(:,1:last_fit_snapshot);
[U,S,V] = svd(Q_fit,'econ');

singular_values = diag(S);
r = rank(Q_fit);
spatial_modes = U(:,1:r);

% Apply this same fitted basis to all snapshots.
B = spatial_modes'*Q;
Q_reconstructed = spatial_modes*B;

validation_indices = last_fit_snapshot+1:last_train_snapshot;
test_indices = last_train_snapshot+1:length(t);

size_Q = size(Q)
n_train
n_test
n_fit
n_validation
basis_cutoff_time = t(last_fit_snapshot)
training_cutoff_time = t(last_train_snapshot)
window_duration = w*dt
r
first_five = singular_values(1:5)
sigma3_over_sigma2 = singular_values(3)/singular_values(2)
size_B = size(B)

fitting_projection_error = ...
    norm(Q_fit-Q_reconstructed(:,1:last_fit_snapshot),'fro')/norm(Q_fit,'fro')

validation_projection_error = ...
    norm(Q(:,validation_indices)-Q_reconstructed(:,validation_indices),'fro') ...
    /norm(Q(:,validation_indices),'fro')

test_projection_error = ...
    norm(Q(:,test_indices)-Q_reconstructed(:,test_indices),'fro') ...
    /norm(Q(:,test_indices),'fro')

figure
plot(singular_values)
xlabel('Singular value index')
ylabel('Singular value')
title('Kinematic flow: SVD of fitting snapshots')

% Show both velocity components together at t = 0.
n_space = numel(x);
u0 = reshape(Q(1:n_space,1),size(x));
v0 = reshape(Q(n_space+1:end,1),size(y));

figure
quiver(x,y,u0,v0)
axis equal
xlabel('x')
ylabel('y')
title('Kinematic velocity field at t = 0')
