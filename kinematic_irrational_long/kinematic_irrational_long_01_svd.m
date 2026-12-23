clear; clc; close all;

A1 = 1;
A2 = 1;

omega1 = pi;
omega2 = sqrt(2)*pi;

phi1 = 2;
phi2 = 2;

dt = 0.02;
duration = 12;
t = 0:dt:duration;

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

w = 5;
history_length = 25;
forecast_horizon = 59;

% Chronological 80/20 split of the operator sequence.
% The first 80 percent contains fitting and validation data.
n_windows = length(t)-w;

n_train = floor(0.8*n_windows);
n_test = n_windows-n_train;

last_train_snapshot = n_train+w;

% Keep the same validation span as the short-record experiment.
n_validation = 42;

last_fit_snapshot = last_train_snapshot-n_validation;
n_fitting_operators = last_fit_snapshot-w;

n_clean_fitting_sequences = ...
    n_fitting_operators-history_length-forecast_horizon+1;

assert(n_clean_fitting_sequences > 0,'Not enough fitting data.');
assert(n_test >= forecast_horizon,'Not enough test data.');

% Same validation forecast lengths: 42, 32, and 21 steps.
validation_origins = last_fit_snapshot + ...
    [0 floor(n_validation/4) floor(n_validation/2)];

validation_horizons = last_train_snapshot-validation_origins;

assert(all(validation_horizons <= forecast_horizon));

% Four test origins, each allowing a full 59-step forecast.
% Each forecast will use observations available at its own origin.
% These overlapping forecasts are not independent trajectories.
last_test_origin = length(t)-forecast_horizon;

test_origins = unique(round(linspace( ...
    last_train_snapshot,last_test_origin,4)));

assert(all(test_origins+forecast_horizon <= length(t)));

% Fit the spatial basis using fitting snapshots only.
Q_fit = Q(:,1:last_fit_snapshot);

[U,S,V] = svd(Q_fit,'econ');

singular_values = diag(S);
r = rank(Q_fit);

spatial_modes = U(:,1:r);

% Apply the fitted basis to every snapshot.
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
n_clean_fitting_sequences

basis_cutoff_time = t(last_fit_snapshot)
training_cutoff_time = t(last_train_snapshot)

validation_origin_times = t(validation_origins)
validation_horizons

test_origin_times = t(test_origins)

forecast_duration = forecast_horizon*dt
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

save('kinematic_irrational_long_01_svd_results.mat', ...
    'A1','A2','omega1','omega2','phi1','phi2','dt','duration','t', ...
    'N','x','y','g1','g2','c1','c2','Q', ...
    'w','history_length','forecast_horizon', ...
    'n_windows','n_train','n_test','n_fitting_operators', ...
    'n_validation','n_clean_fitting_sequences', ...
    'last_fit_snapshot','last_train_snapshot', ...
    'validation_origins','validation_horizons','test_origins', ...
    'U','S','V','singular_values','r','spatial_modes','B', ...
    'Q_reconstructed','fitting_projection_error', ...
    'validation_projection_error','test_projection_error');

figure

plot(singular_values)

xlabel('Singular value index')
ylabel('Singular value')
title('Long irrational flow: SVD of fitting snapshots')

figure

lines = plot(t,[c1;c2]');

hold on
xline(basis_cutoff_time,':')
xline(training_cutoff_time,'--')
hold off

xlabel('Time')
ylabel('Prescribed temporal amplitude')
legend(lines,'c1','c2')
title('Long irrational flow: temporal amplitudes')

disp('Long-record Code 1 finished.')