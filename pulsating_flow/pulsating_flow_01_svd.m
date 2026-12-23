clear; clc; close all;

% Original pulsating velocity field
T = 2;
dt = 0.02;
t = 0:dt:3*T;

[x,y] = meshgrid(linspace(1,2,10));

a = 0.5 + 0.4*sin(2*pi*t/T);
g = [-(x(:)-1.5); y(:)-1.5];

Q = g*a;

% Split for the upcoming operator-learning experiment
w = 1;
history_length = 25;
training_end = 4.82;

last_train_snapshot = round(training_end/dt) + 1;

n_windows = length(t) - w;
n_train = last_train_snapshot - w;
n_test = n_windows - n_train;

% Chronological validation inside the training segment
n_examples = n_train - history_length;
n_fit = floor(0.8*n_examples);
n_validation = n_examples - n_fit;

last_fit_operator = history_length + n_fit;
last_fit_snapshot = last_fit_operator + w;

% SVD uses fitting snapshots only
Q_fit = Q(:,1:last_fit_snapshot);

[U,S,V] = svd(Q_fit,'econ');

singular_values = diag(S);
r = rank(Q_fit);

spatial_modes = U(:,1:r);

% Project all snapshots using the fitted basis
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

r
first_five = singular_values(1:5)
sigma2_over_sigma1 = singular_values(2)/singular_values(1)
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

figure
plot(singular_values)
xlabel('Singular value index')
ylabel('Singular value')
title('SVD of fitting snapshots')

% Velocity field at t = 0
n_space = numel(x);

u0 = reshape(Q(1:n_space,1),size(x));
v0 = reshape(Q(n_space+1:end,1),size(y));

figure
quiver(x,y,u0,v0)
axis equal
xlabel('x')
ylabel('y')
title('Pulsating velocity field at t = 0')