clear; clc;
make_plots = true;

source = chooseFile(fullfile(pwd,'kolmogorov_high_rank_results', ...
    'pidmd_shift','shift_pidmd_validation.mat'), ...
    'Select shift_pidmd_validation.mat from Code 33');

R = load(source,'cfg','prepared','stamp','models');
prepared = chooseFile(R.prepared,'Select high_rank_dmd_prepared.mat');

info = dir(prepared);
assert(isequal([info.bytes info.datenum],R.stamp), ...
    'Code 30 changed after Code 33. Rerun Code 33 first.');

S = load(prepared,'settings','A_sequences','condition_numbers','fit_errors', ...
    'window_table','baseline_table','geometry','snapshot_energy');

cfg.version = 1;
cfg.r = 150;
cfg.w = 200;
cfg.p = 5;
cfg.n_fit = 320;
cfg.n_development = 400;
cfg.origins = [320 340 360 380];
cfg.horizons = [1 5 10 20];
cfg.symmetry_confirmed = false;
cfg.test_evaluated = false;
cfg.previously_explored_record = true;

cfg.operator_end_snapshots = cfg.w+(1:cfg.n_development-cfg.w);
cfg.fitting_operator_count = cfg.n_fit-cfg.w;
cfg.fitting_target_columns = cfg.p+1:cfg.fitting_operator_count;
cfg.initialization = 'Observed history and state available at each origin';
cfg.reference = 'Measured future window operators are scoring diagnostics only';

assert(R.cfg.r == cfg.r && R.cfg.n_fit == cfg.n_fit ...
    && R.cfg.n_development == cfg.n_development);
assert(isequal(R.cfg.origins,cfg.origins));
assert(S.settings.w == cfg.w && isequal(S.settings.origins,cfg.origins) ...
    && isequal(S.settings.horizons,cfg.horizons));
assert(isequal(cfg.w+cfg.fitting_target_columns,206:320));

info = dir(source);
source_stamp = [info.bytes info.datenum];

out = fullfile(fileparts(source),'window_200');
if ~isfolder(out)
    mkdir(out);
end

original_rank = find(S.settings.ranks == cfg.r);
assert(isscalar(original_rank) ...
    && S.window_table.valid_case(original_rank) == 1);
assert(isequal(size(S.A_sequences{original_rank}), ...
    [cfg.r^2,cfg.n_development-cfg.w]));

G = S.geometry{original_rank};
case_files = cell(5,1);
cases = cell(5,1);

fprintf(['120 fitting operators, 80 validation operators, ' ...
    '115 fitting history-target pairs.\n']);
fprintf('Bases stay fixed. No FFT or spatial POD is recomputed.\n');

for k = 1:5
    case_files{k} = fullfile(out,sprintf('window_case_%d.mat',k));
    reuse = false;

    if isfile(case_files{k})
        old = load(case_files{k},'C','saved_cfg','saved_stamp');
        reuse = isequaln(old.saved_cfg,cfg) ...
            && isequal(old.saved_stamp,source_stamp);
    end

    if reuse
        C = old.C;
        fprintf('Reusing completed %s.\n',C.name);

    else
        C.name = R.models{k}.name;
        C.B = double(R.models{k}.B);
        C.r = cfg.r;
        C.kind = "ordinary";
        C.blocks = {};
        C.shift = [];
        C.dimension = 0;
        C.q = cfg.r^2;
        C.weights = ones(C.q,1);

        if k > 1
            C.dimension = floor(k/2);

            if mod(k,2) == 1
                C.kind = "piDMD";

                cache = chooseFile(fullfile(fileparts(source), ...
                    sprintf('fourier_basis_dim_%d.mat',C.dimension)), ...
                    'Select the matching Code 33 Fourier-basis file');

                D = load(cache,'bundle','saved_cfg','saved_stamp');

                assert(isequaln(D.saved_cfg,R.cfg) ...
                    && isequal(D.saved_stamp,R.stamp));
                assert(norm(D.bundle.B-C.B,'fro') ...
                    < 1e-10*max(1,norm(C.B,'fro')));

                [C.blocks,C.weights] = ...
                    parameterLayout(D.bundle.blocks,cfg.r);

                C.q = numel(C.weights);
                C.shift = D.bundle.shift;
                assert(C.q == R.models{k}.parameters);
                clear D
            end
        end

        fprintf('\nBuilding %s: %d independent coefficients...\n', ...
            C.name,C.q);

        n = cfg.n_development-cfg.w;
        C.coefficients = zeros(C.q,n);
        C.spectra = complex(zeros(cfg.r,n));
        C.condition = zeros(1,n);
        C.identified = zeros(1,n);
        C.fit_error = zeros(1,n);
        C.packing_error = 0;
        C.spectrum_check_error = 0;
        C.shift_error = NaN;
        C.checked_windows = [1 cfg.fitting_operator_count n];

        [whole,~,~,~] = fitWindow(C,1,cfg.n_fit);
        C.code33_difference = ...
            norm(decode(C,whole)-R.models{k}.A,'fro') ...
            /max(norm(R.models{k}.A,'fro'),eps);

        assert(C.code33_difference < 1e-8, ...
            'Code 33 operator was not reproduced.');

        for j = 1:n
            if k == 1
                % Reuse the original POD fits from Code 30.
                p = double(S.A_sequences{original_rank}(:,j));
                condition = S.condition_numbers(original_rank,j);
                identified = cfg.r;
                residual = S.fit_errors(original_rank,j);
            else
                [p,condition,identified,residual] = ...
                    fitWindow(C,j,j+cfg.w);
            end

            C.coefficients(:,j) = p;
            C.condition(j) = condition;
            C.identified(j) = identified;
            C.fit_error(j) = residual;
            C.spectra(:,j) = coefficientSpectrum(C,p);

            if ismember(j,C.checked_windows)
                A = decode(C,p);
                weighted_norm = sqrt(sum(C.weights.*p.^2));

                C.packing_error = max(C.packing_error, ...
                    abs(norm(A,'fro')-weighted_norm) ...
                    /max(norm(A,'fro'),eps));

                if C.kind == "piDMD"
                    C.spectrum_check_error = ...
                        max(C.spectrum_check_error, ...
                        sqrt(matchCost(C.spectra(:,j),eig(A))/cfg.r));

                    defect = norm(A*C.shift-C.shift*A,'fro') ...
                        /max(norm(A,'fro'),eps);

                    if isnan(C.shift_error)
                        C.shift_error = 0;
                    end

                    C.shift_error = max(C.shift_error,defect);
                end
            end

            if mod(j,25) == 0
                fprintf('  Finished operator %d of %d.\n',j,n);
            end
        end

        assert(C.packing_error < 1e-10 ...
            && C.spectrum_check_error < 1e-6);

        if C.kind == "piDMD"
            assert(C.shift_error < 1e-10);
        end

        assert(all(isfinite(C.coefficients(:))) ...
            && all(isfinite(C.spectra(:))));

        % Prepare fitting-only scales for the later NN experiment.
        nf = cfg.fitting_operator_count;
        C.scales.mu = mean(C.coefficients(:,1:nf),2);
        C.scales.sigma = ...
            max(std(C.coefficients(:,1:nf),0,2),1e-6);

        Zfit = (C.coefficients(:,1:nf)-C.scales.mu) ...
            ./C.scales.sigma;

        C.scales.delta = max(std(diff(Zfit,1,2),0,2),1e-3);
        C.fit_targets = cfg.fitting_target_columns;
        C.operator_end_snapshots = cfg.operator_end_snapshots;
        C.geometry = geometry(C.B,S.snapshot_energy,G,cfg);

        fprintf('  Scoring frozen and diagnostic forecasts...\n');

        [C.frozen,C.diagnostic, ...
            C.rolling_previous,C.rolling_diagnostic] = baselines(C,cfg);

        C.input_policy = ...
            ['Past operator coefficients only. ' ...
            'Future coefficients are scoring targets.'];

        if k == 1
            old_table = S.baseline_table( ...
                S.baseline_table.r == cfg.r,:);

            reference = [old_table.frozen_error_B, ...
                old_table.frozen_standard_error_Q, ...
                old_table.frozen_preserved_error_Q, ...
                old_table.persistence_error_Q, ...
                old_table.projection_error_Q];

            C.code30_difference = ...
                max(abs(C.frozen(:,3:7)-reference),[],'all');

            assert(C.code30_difference < 1e-8, ...
                'Code 30 baseline was not reproduced.');
        else
            C.code30_difference = NaN;
        end

        saved_cfg = cfg;
        saved_stamp = source_stamp;

        save(case_files{k},'C','saved_cfg','saved_stamp','-v7.3');
    end

    cases{k} = C;
    clear C old Zfit
end

%% Tables
% Metrics use full matrices even when coefficients are compressed.

method = strings(5,1);
protocol = zeros(5,6);
windows = zeros(5,8);
validation = zeros(5,8);
rolling = zeros(5,8);
checks = zeros(5,6);
horizon_method = strings(20,1);
horizon_rows = zeros(20,9);

for k = 1:5
    C = cases{k};
    method(k) = C.name;
    nf = cfg.fitting_operator_count;
    fit = 1:nf;
    val = nf+1:numel(C.condition);

    protocol(k,:) = [C.r,C.q,cfg.w,cfg.p,nf,numel(C.fit_targets)];

    windows(k,:) = [min(C.identified), ...
        max(C.condition(fit)),max(C.condition(val)), ...
        max(C.fit_error(fit)),max(C.fit_error(val)), ...
        max(abs(C.spectra(:,fit)),[],'all'), ...
        max(abs(C.spectra(:,val)),[],'all'),C.shift_error];

    f = C.frozen(end,:);
    d = C.diagnostic(end,:);
    validation(k,:) = [f(1:2),f(4:5),d(4:5),f(6:7)];

    p = C.rolling_previous;
    d = C.rolling_diagnostic;
    rolling(k,:) = [p(1:2),p(4:5),d(4:5),p(6:7)];

    checks(k,:) = [numel(C.checked_windows), ...
        C.code33_difference,C.code30_difference,C.packing_error, ...
        C.spectrum_check_error,C.shift_error];

    rows = (k-1)*4+(1:4);
    horizon_method(rows) = C.name;

    horizon_rows(rows,:) = [cfg.horizons', ...
        C.frozen(:,1:2),C.frozen(:,4:5), ...
        C.diagnostic(:,4:5),C.frozen(:,6:7)];
end

protocol_table = array2table(protocol,'VariableNames', ...
    {'r','independent_coefficients','window_pairs','history', ...
    'fitting_operators','fitting_examples'});
protocol_table = addvars(protocol_table,method,'Before',1);

window_table = array2table(windows,'VariableNames', ...
    {'minimum_identified_dimensions','max_fitting_condition', ...
    'max_validation_condition','max_fitting_fit_error', ...
    'max_validation_fit_error','max_fitting_abs_eig', ...
    'max_validation_abs_eig','shift_commutator'});
window_table = addvars(window_table,method,'Before',1);

names = {'frozen_operator_RMSE','frozen_spectrum_RMSE', ...
    'frozen_standard_error_Q','frozen_preserved_error_Q', ...
    'diagnostic_standard_error_Q','diagnostic_preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q'};

validation_table = array2table(validation,'VariableNames',names);
validation_table = addvars(validation_table,method,'Before',1);

names{1} = 'previous_operator_RMSE';
names{2} = 'previous_spectrum_RMSE';
names{3} = 'previous_standard_error_Q';
names{4} = 'previous_preserved_error_Q';

one_step_table = array2table(rolling,'VariableNames',names);
one_step_table = addvars(one_step_table,method,'Before',1);

horizon_table = array2table(horizon_rows,'VariableNames', ...
    [{'steps'},validation_table.Properties.VariableNames(2:end)]);
horizon_table = addvars(horizon_table,horizon_method, ...
    'Before',1,'NewVariableNames','method');

verification_table = array2table(checks,'VariableNames', ...
    {'checked_windows','code33_difference','code30_difference', ...
    'packing_error','spectrum_check_error','shift_commutator'});
verification_table = addvars(verification_table,method,'Before',1);

disp(protocol_table)
disp(window_table)
disp(validation_table)
disp(one_step_table)
disp(verification_table)

save(fullfile(out,'window_comparison.mat'), ...
    'cfg','source','prepared','source_stamp','case_files', ...
    'protocol_table','window_table','validation_table', ...
    'one_step_table','horizon_table','verification_table','-v7.3');

writetable(protocol_table,fullfile(out,'protocol.csv'));
writetable(window_table,fullfile(out,'windows.csv'));
writetable(validation_table,fullfile(out,'validation.csv'));
writetable(one_step_table,fullfile(out,'one_step.csv'));
writetable(horizon_table,fullfile(out,'horizons.csv'));
writetable(verification_table,fullfile(out,'verification.csv'));

fprintf('Saved sequences and tables in %s\n',out);

%% Native MATLAB plots

if make_plots
    figure('Color','w','Name','Window DMD validation');

    for panel = 1:2
        subplot(1,2,panel);
        hold on

        for k = 1:5
            rows = horizon_table.method == method(k);

            if panel == 1
                y = horizon_table.frozen_standard_error_Q(rows);
            else
                y = horizon_table.frozen_preserved_error_Q(rows);
            end

            plot(cfg.horizons,y,'o-','DisplayName',method(k));
        end

        plot(cfg.horizons,cases{1}.frozen(:,6),'k:', ...
            'DisplayName','Field persistence');

        xlabel('Forecast steps');
        ylabel('Relative field error');
        grid on

        if panel == 1
            title('Standard reconstruction');
        else
            title('Residual preserved');
        end

        legend('Location','best');
        hold off
    end

    figure('Color','w','Name','Window operator evolution');

    subplot(2,1,1);
    hold on

    for k = 1:5
        plot(cfg.operator_end_snapshots, ...
            max(abs(cases{k}.spectra),[],1), ...
            'DisplayName',method(k));
    end

    xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot');
    ylabel('Spectral radius');
    grid on
    legend('Location','best')

    subplot(2,1,2);
    hold on

    for k = 1:5
        C = cases{k};
        delta = diff(C.coefficients,1,2);
        change = sqrt(sum(C.weights.*delta.^2,1));

        previous = sqrt(sum(C.weights ...
            .*C.coefficients(:,1:end-1).^2,1));

        plot(cfg.operator_end_snapshots(2:end), ...
            change./max(previous,eps),'DisplayName',method(k));
    end

    xline(320,'k--','Fitting cutoff','HandleVisibility','off');
    xlabel('Window end snapshot');
    ylabel('Relative operator change');
    grid on
    legend('Location','best')
end

disp('Code 34 finished. Fixed bases, sliding-window operators. No NN or test evaluation.');
disp('Frozen forecasts use the last observed window operator at each origin.');
disp('Measured future window operators are diagnostics, not forecasts or true physical operators.');
disp('Spectrum RMSE is relative to each method''s own measured window fits.');
disp('Rolling one-step scores all 80 validation targets. Autonomous one-step uses four origins.');

%% Local functions

function [blocks,weights] = parameterLayout(source,r)
    blocks = cell(size(source));
    weights = zeros(0,1);
    covered = [];

    for j = 1:numel(source)
        b = source{j};
        m = size(b.U,2);
        count = m*m;

        if ~b.real_mode
            count = 2*count;
        end

        b = struct('rows',b.rows,'m',m,'real_mode',b.real_mode, ...
            'frequency_index',b.frequency_index, ...
            'indices',numel(weights)+(1:count));

        blocks{j} = b;
        weights = [weights; ...
            (2-double(b.real_mode))*ones(count,1)];

        covered = [covered;b.rows(:)];
    end

    assert(isequal(sort(covered),(1:r)'));
end

function [p,condition,identified,residual] = fitWindow(C,first,last)
    X = C.B(:,first:last-1);
    Y = C.B(:,first+1:last);

    if C.kind == "ordinary"
        [A,condition,identified] = leastSquares(X,Y);
        p = A(:);
        residual = norm(Y-A*X,'fro')/max(norm(Y,'fro'),eps);

    else
        p = zeros(C.q,1);
        condition = 0;
        identified = 0;
        squared_error = 0;

        for j = 1:numel(C.blocks)
            b = C.blocks{j};
            m = b.m;

            if b.real_mode
                x = X(b.rows,:);
                y = Y(b.rows,:);
                weight = 1;
            else
                x = (X(b.rows(1:m),:) ...
                    +1i*X(b.rows(m+1:end),:))/sqrt(2);

                y = (Y(b.rows(1:m),:) ...
                    +1i*Y(b.rows(m+1:end),:))/sqrt(2);

                weight = 2;
            end

            [A,c,id] = leastSquares(x,y);

            if b.real_mode
                p(b.indices) = real(A(:));
            else
                p(b.indices) = [real(A(:));imag(A(:))];
            end

            condition = max(condition,c);
            identified = identified+weight*id;
            squared_error = squared_error ...
                +weight*norm(y-A*x,'fro')^2;
        end

        residual = sqrt(squared_error)/max(norm(Y,'fro'),eps);
    end
end

function A = decode(C,p)
    if C.kind == "ordinary"
        A = reshape(p,C.r,C.r);
        return
    end

    A = zeros(C.r);

    for j = 1:numel(C.blocks)
        b = C.blocks{j};
        m = b.m;
        values = p(b.indices);
        re = reshape(values(1:m*m),m,m);

        if b.real_mode
            A(b.rows,b.rows) = re;
        else
            im = reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows) = [re,-im;im,re];
        end
    end
end

function e = coefficientSpectrum(C,p)
    if C.kind == "ordinary"
        e = eig(reshape(p,C.r,C.r));
        return
    end

    e = complex(zeros(C.r,1));
    next = 1;

    for j = 1:numel(C.blocks)
        b = C.blocks{j};
        m = b.m;
        values = p(b.indices);
        A = reshape(values(1:m*m),m,m);

        if ~b.real_mode
            A = A+1i*reshape(values(m*m+1:end),m,m);
        end

        roots = eig(A);

        if ~b.real_mode
            roots = [roots;conj(roots)];
        end

        e(next:next+numel(roots)-1) = roots;
        next = next+numel(roots);
    end
end

function [A,condition,identified] = leastSquares(X,Y)
    [U,D,V] = svd(X,'econ');
    s = diag(D);
    keep = s > max(size(X))*eps(max(s));
    identified = sum(keep);

    A = ((Y*V(:,keep))./s(keep)')*U(:,keep)';
    condition = Inf;

    if identified == size(X,1)
        condition = s(1)/s(end);
    end
end

function V = geometry(B,energy,G,cfg)
    V.field_energy = G.field_energy;
    V.persistence_energy = G.persistence_energy;
    V.rolling_field_energy = G.rolling_field_energy;
    V.rolling_persistence_energy = G.rolling_persistence_energy;

    residual = cleanEnergy(energy-sum(B.^2,1),energy);
    H = max(cfg.horizons);
    V.projection_energy = zeros(size(G.field_energy));
    V.unresolved_energy = V.projection_energy;

    for j = 1:numel(cfg.origins)
        o = cfg.origins(j);
        target = o+(1:H);

        V.projection_energy(1,:,j) = residual(target);

        V.unresolved_energy(1,:,j) = cleanEnergy( ...
            G.persistence_energy(1,:,j) ...
            -sum((B(:,o)-B(:,target)).^2,1),energy(target));
    end

    target = cfg.n_fit+1:cfg.n_development;

    V.rolling_projection_energy = reshape(residual(target),1,[]);

    V.rolling_unresolved_energy = cleanEnergy( ...
        reshape(G.rolling_persistence_energy,1,[]) ...
        -sum((B(:,target-1)-B(:,target)).^2,1),energy(target));
end

function [frozen,diagnostic,previous,observed] = baselines(C,cfg)
    H = max(cfg.horizons);
    no = numel(cfg.origins);
    bf = zeros(C.r,H,no);
    bd = bf;
    truth = bf;
    op_error = zeros(1,H,no);
    spectral_error = op_error;

    for j = 1:no
        o = cfg.origins(j);
        index = o-cfg.w;

        A0 = decode(C,C.coefficients(:,index));
        sf = C.B(:,o);
        sd = sf;

        for h = 1:H
            sf = A0*sf;
            sd = decode(C,C.coefficients(:,index+h))*sd;

            bf(:,h,j) = sf;
            bd(:,h,j) = sd;
            truth(:,h,j) = C.B(:,o+h);

            delta = C.coefficients(:,index) ...
                -C.coefficients(:,index+h);

            op_error(1,h,j) = sum(C.weights.*delta.^2);

            spectral_error(1,h,j) = matchCost( ...
                C.spectra(:,index),C.spectra(:,index+h));
        end
    end

    V = C.geometry;
    frozen = zeros(numel(cfg.horizons),7);
    diagnostic = frozen;

    for j = 1:numel(cfg.horizons)
        h = cfg.horizons(j);

        frozen(j,:) = [ ...
            sqrt(sum(op_error(:,1:h,:),'all')/(C.r^2*h*no)), ...
            sqrt(sum(spectral_error(:,1:h,:),'all')/(C.r*h*no)), ...
            fieldMetrics(bf(:,1:h,:),truth(:,1:h,:), ...
            V.field_energy(:,1:h,:),V.projection_energy(:,1:h,:), ...
            V.unresolved_energy(:,1:h,:),V.persistence_energy(:,1:h,:))];

        diagnostic(j,:) = [0,0, ...
            fieldMetrics(bd(:,1:h,:),truth(:,1:h,:), ...
            V.field_energy(:,1:h,:),V.projection_energy(:,1:h,:), ...
            V.unresolved_energy(:,1:h,:),V.persistence_energy(:,1:h,:))];
    end

    target = cfg.n_fit+1:cfg.n_development;
    N = numel(target);
    bp = zeros(C.r,N);
    bo = bp;
    op = 0;
    sp = 0;

    for j = 1:N
        index = target(j)-cfg.w;

        bp(:,j) = decode(C,C.coefficients(:,index-1)) ...
            *C.B(:,target(j)-1);

        bo(:,j) = decode(C,C.coefficients(:,index)) ...
            *C.B(:,target(j)-1);

        delta = C.coefficients(:,index) ...
            -C.coefficients(:,index-1);

        op = op+sum(C.weights.*delta.^2);

        sp = sp+matchCost( ...
            C.spectra(:,index-1),C.spectra(:,index));
    end

    previous = [sqrt(op/(C.r^2*N)),sqrt(sp/(C.r*N)), ...
        fieldMetrics(bp,C.B(:,target),V.rolling_field_energy, ...
        V.rolling_projection_energy,V.rolling_unresolved_energy, ...
        V.rolling_persistence_energy)];

    observed = [0,0, ...
        fieldMetrics(bo,C.B(:,target),V.rolling_field_energy, ...
        V.rolling_projection_energy,V.rolling_unresolved_energy, ...
        V.rolling_persistence_energy)];
end

function values = fieldMetrics( ...
        prediction,truth,energy,projection,unresolved,persistence)

    difference = prediction-truth;
    e = norm(difference(:));
    denominator = sqrt(sum(energy(:)));

    values = [ ...
        e/max(norm(truth(:)),eps), ...
        hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator, ...
        sqrt(sum(projection(:)))/denominator];
end

function value = matchCost(a,b)
    scale = max([1;abs(a);abs(b)]);
    cost = abs(a/scale-b.'/scale).^2;
    order = minimumAssignment(cost);
    difference = scale*abs(a/scale-b(order)/scale);
    value = sum(difference.^2);
end

function assignment = minimumAssignment(cost)
    n = size(cost,1);
    u = zeros(n+1,1);
    v = u;
    matching = u;
    way = u;

    for row = 1:n
        matching(1) = row;
        column = 1;
        minimum = Inf(n+1,1);
        used = false(n+1,1);

        while true
            used(column) = true;
            current = matching(column);
            candidates = find(~used(2:end))+1;

            reduced = cost(current,candidates-1)' ...
                -u(current+1)-v(candidates);

            better = reduced < minimum(candidates);
            improved = candidates(better);
            minimum(improved) = reduced(better);
            way(improved) = column;

            [delta,index] = min(minimum(candidates));
            next = candidates(index);

            active = find(used);
            u(matching(active)+1) = u(matching(active)+1)+delta;
            v(active) = v(active)-delta;
            minimum(~used) = minimum(~used)-delta;

            column = next;

            if matching(column) == 0
                break
            end
        end

        while column ~= 1
            previous = way(column);
            matching(column) = matching(previous);
            column = previous;
        end
    end

    assignment = zeros(n,1);

    for j = 2:n+1
        assignment(matching(j)) = j-1;
    end
end

function e = cleanEnergy(e,reference)
    assert(all(e(:) >= -1e-9*max(reference(:))), ...
        'Projection energy check failed.');
    e = max(e,0);
end

function path = chooseFile(path,message)
    if isfile(path)
        return
    end

    [file,folder] = uigetfile('*.mat',message);
    assert(~isequal(file,0),'No file selected.');
    path = fullfile(folder,file);
end