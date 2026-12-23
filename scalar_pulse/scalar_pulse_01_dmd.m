clear; clc; close all;

% Our original scalar pulse
T = 2;
dt = 0.02;
t = 0:dt:3*T;

v = sin(2*pi*t/T) + 2;

% Sliding windows and chronological 80/20 split
w = 10;
n_windows = length(v) - w;

n_train = floor(0.8*n_windows);
n_test = n_windows - n_train;
last_train_snapshot = n_train + w;

% SVD check on training snapshots
r = rank(v(1:last_train_snapshot))
training_singular_value = svd(v(1:last_train_snapshot))

Atilde = zeros(1,n_windows);
Acheck = zeros(1,n_windows);
fit_error = zeros(1,n_windows);

for k = 1:n_windows

    X = v(k:k+w-1);
    X2 = v(k+1:k+w);

    %DMD calculation
    [U,S,V] = svd(X,'econ');

    U = U(:,1:r);
    S = S(1:r,1:r);
    V = V(:,1:r);

    Atilde(k) = U'*X2*V*inv(S);

    % Independent scalar check
    Acheck(k) = X2*X'/(X*X');

    fit_error(k) = norm(X2-U*Atilde(k)*U'*X,'fro') ...
        /norm(X2,'fro');

    % Keep the final training-window model
    if k == n_train

        [W,eigs] = eig(Atilde(k));
        Phi = X2*V*inv(S)*W;
        X_reference = X;

    end

end

A_train = Atilde(1:n_train);
A_test = Atilde(n_train+1:end);

t_A = t(w+1:end);
t_test = t_A(n_train+1:end);

n_train
n_test
window_duration = w*dt
training_cutoff_time = t(last_train_snapshot)

max_difference = max(abs(Atilde-Acheck))
max_training_fit_error = max(fit_error(1:n_train))

period_steps = round(T/dt);
period_error = max(abs( ...
    A_train(period_steps+1:end) ...
    - A_train(1:end-period_steps)))

% Operator sequence
figure
plot(t_A,Atilde)
hold on
xline(training_cutoff_time,'--')
hold off
xlabel('Window end time')
ylabel('Atilde')
legend('Reference operators','Training cutoff')
title('Sliding-window DMD operators')

% Standard DMD reconstruction
x1 = X_reference(:,1);
b0 = Phi\x1;
mu = diag(eigs);

t_DMD = t(n_train:end);
temporal = zeros(r,length(t_DMD));

for i = 1:length(t_DMD)

    temporal(:,i) = b0.*mu.^(i-1);

end

X_dmd = Phi*temporal;

% Original signal versus standard DMD
figure
plot(t_DMD,[v(n_train:end); real(X_dmd)]')
hold on
xline(training_cutoff_time,'--')
hold off
xlabel('Time')
ylabel('v')
legend('Original data','Standard DMD','Training cutoff')
title('Standard DMD: reconstruction and forecast')

%Plot
figure
theta = (0:100)*2*pi/100;
plot(cos(theta),sin(theta),'k--')
hold on
grid on
scatter(real(mu),imag(mu),36,'k','o')
hold off
axis([-1.1 1.1 -1.1 1.1])
axis equal
xlabel('Real part')
ylabel('Imaginary part')
title('DMD spectrum: final training window')