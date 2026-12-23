clear; clc;

make_plots = true;
r = 150;

%% Load Code 30 results

prepared = chooseFile( ...
    fullfile(pwd,'kolmogorov_high_rank_results', ...
    'high_rank_dmd_prepared.mat'), ...
    'Select high_rank_dmd_prepared.mat');

S = load(prepared,'settings','source_file','snapshot_file', ...
    'B_all','geometry','snapshot_energy');

assert(S.settings.n_fit == 320 ...
    && S.settings.n_development == 400);

assert(size(S.B_all,1) >= r);

source = chooseFile(S.source_file, ...
    'Select the original Code 1 SVD results');

meta = load(source,'k','reader_fields', ...
    'snapshot_indices','mean_removed');

assert(meta.k == 256 && ~meta.mean_removed);
assert(isequal(meta.reader_fields(:)',[1 3]));

snapshot = chooseFile(S.snapshot_file, ...
    'Select kolmogorov_velocity_snapshots.mat');

M = matfile(snapshot);

fields = M.reader_fields;
indices = M.snapshot_indices;

assert(isequal(fields(:)',[1 3]));

assert(isequal( ...
    reshape(indices(1:400),[],1), ...
    reshape(meta.snapshot_indices(1:400),[],1)));

%% Settings

cfg.version = 1;
cfg.r = r;
cfg.grid = meta.k;

cfg.n_fit = 320;
cfg.n_development = 400;

cfg.origins = [320 340 360 380];
cfg.horizons = [1 5 10 20];

cfg.batch = 16;
cfg.candidate_dimensions = [1 2];

cfg.symmetry_confirmed = false;
cfg.test_evaluated = false;
cfg.previously_explored_record = true;

cfg.spectrum_units = 'Eigenvalues per stored snapshot step';

cfg.reference = ...
    'Baddoo et al. (2023), section 4.1.1';

cfg.adaptation = ...
    'Fitting-only Fourier/POD bases with 150 real dimensions total';

info = dir(prepared);
stamp = [info.bytes info.datenum];

out = fullfile(fileparts(prepared),'pidmd_shift');

if ~isfolder(out)
    mkdir(out);
end

%% Common validation norms

% Future observations enter scoring only.
H = max(cfg.horizons);
origins = cfg.origins;
targets = (1:H)'+origins;

field_energy = reshape( ...
    S.snapshot_energy(targets),1,H,[]);

persistence_energy = zeros(size(field_energy));

for j = 1:numel(origins)

    q0 = double(M.Q(:,origins(j)));
    q1 = double(M.Q(:,targets(:,j)'));

    persistence_energy(1,:,j) = sum((q0-q1).^2,1);

end

clear q0 q1

%% Ordinary POD control

% All models use the same 319 fitting pairs.
models = cell(5,1);
basis_rows = zeros(3,4);

basis_names = [ ...
    "Original POD"; ...
    "Fourier/POD: dim 1"; ...
    "Fourier/POD: dim 2"];

B = double(S.B_all(1:r,:));

[A,condition,identified] = fitMatrix( ...
    B(:,1:319),B(:,2:320));

models{1} = modelRecord( ...
    "POD: ordinary",A,B,r*r,condition,identified,NaN);

basis_rows(1,:) = basisStats( ...
    B,S.snapshot_energy,cfg,NaN);

clear A B

%% Fit the two candidate shift-invariant models

for dimension = cfg.candidate_dimensions

    cache = fullfile(out, ...
        sprintf('fourier_basis_dim_%d.mat',dimension));

    reuse = false;

    if isfile(cache)

        old = load(cache, ...
            'bundle','saved_cfg','saved_stamp');

        reuse = isequaln(old.saved_cfg,cfg) ...
            && isequal(old.saved_stamp,stamp);

    end

    if reuse

        bundle = old.bundle;

        fprintf('Reusing completed grid-dimension-%d fit.\n', ...
            dimension);

    else

        bundle = shiftBasis( ...
            M,S.snapshot_energy,cfg,dimension);

        saved_cfg = cfg;
        saved_stamp = stamp;

        save(cache,'bundle','saved_cfg', ...
            'saved_stamp','-v7.3');

    end

    B = bundle.B;

    % Ordinary DMD in exactly the same Fourier/POD basis.
    [Afree,condition,identified] = fitMatrix( ...
        B(:,1:319),B(:,2:320));

    defect_free = commutator(Afree,bundle.shift);
    defect_pi = commutator(bundle.A,bundle.shift);

    assert(defect_pi < 1e-10, ...
        'The structured model failed its shift check.');

    i = 2*dimension;

    models{i} = modelRecord( ...
        "Dim "+dimension+": ordinary", ...
        Afree,B,r*r,condition,identified,defect_free);

    models{i+1} = modelRecord( ...
        "Dim "+dimension+": piDMD", ...
        bundle.A,B,bundle.parameters,bundle.max_condition, ...
        bundle.identified_dimensions,defect_pi);

    basis_rows(dimension+1,:) = basisStats( ...
        B,S.snapshot_energy,cfg,bundle.parseval_error);

    % Ordinary POD minimizes fitting projection error at this dimension.
    assert(basis_rows(dimension+1,2) ...
        >= basis_rows(1,2)-1e-8, ...
        'Structured basis exceeded optimal fitting POD energy.');

    writetable(bundle.block_table, ...
        fullfile(out,sprintf('blocks_dim_%d.csv',dimension)));

    clear bundle old B Afree

end

%% Fixed-model autonomous validation

model_values = zeros(5,7);
horizon_values = zeros(5*numel(cfg.horizons),6);

method = strings(5,1);
horizon_method = strings(size(horizon_values,1),1);

eigenvalues = cell(5,1);

for k = 1:numel(models)

    C = models{k};
    method(k) = C.name;

    eigenvalues{k} = eig(C.A);

    fit_error = norm( ...
        C.B(:,2:320)-C.A*C.B(:,1:319),'fro') ...
        /max(norm(C.B(:,2:320),'fro'),eps);

    model_values(k,:) = [ ...
        r,C.parameters,C.identified,fit_error, ...
        C.condition,max(abs(eigenvalues{k})),C.shift_defect];

    values = fieldScores( ...
        C.A,C.B,S.snapshot_energy,field_energy, ...
        persistence_energy,cfg);

    rows = (k-1)*numel(cfg.horizons) ...
        +(1:numel(cfg.horizons));

    horizon_values(rows,:) = [cfg.horizons',values];
    horizon_method(rows) = C.name;

    fprintf('Evaluated %s.\n',C.name);

end

%% Tables

basis_table = array2table(basis_rows,'VariableNames', ...
    {'real_dimensions','fitting_projection_error_Q', ...
    'validation_projection_error_Q','FFT_parseval_error'});

basis_table = addvars(basis_table,basis_names, ...
    'Before',1,'NewVariableNames','basis');

model_table = array2table(model_values,'VariableNames', ...
    {'real_dimensions','operator_parameters', ...
    'identified_dimensions','fitting_error_B', ...
    'max_fitting_condition','max_abs_eigenvalue', ...
    'shift_commutator'});

model_table = addvars(model_table,method,'Before',1);

horizon_table = array2table(horizon_values,'VariableNames', ...
    {'steps','error_B','standard_error_Q','preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q'});

horizon_table = addvars(horizon_table,horizon_method, ...
    'Before',1,'NewVariableNames','method');

validation_table = horizon_table( ...
    horizon_table.steps == H,:);

disp(basis_table)
disp(model_table)
disp(validation_table)

%% Save before plotting

save(fullfile(out,'shift_pidmd_validation.mat'), ...
    'cfg','prepared','source','snapshot','stamp', ...
    'models','eigenvalues','basis_table','model_table', ...
    'horizon_table','validation_table','-v7.3');

writetable(basis_table,fullfile(out,'basis_table.csv'));
writetable(model_table,fullfile(out,'model_table.csv'));
writetable(horizon_table,fullfile(out,'horizon_table.csv'));
writetable(validation_table,fullfile(out,'validation_table.csv'));

fprintf('Saved results in %s\n',out);

disp('Both grid directions remain unconfirmed symmetry hypotheses.');
disp('Validation scores assess prediction, not proof of a physical symmetry.');
disp('Operator parameter counts hold the learned basis fixed.');

%% Native MATLAB plots

if make_plots

    figure('Color','w', ...
        'Name','Shift-invariant DMD validation');

    for panel = 1:2

        subplot(1,2,panel)
        hold on

        for k = 1:numel(models)

            rows = horizon_table.method == method(k);

            if panel == 1
                y = horizon_table.standard_error_Q(rows);
            else
                y = horizon_table.preserved_error_Q(rows);
            end

            plot(cfg.horizons,y,'o-', ...
                'DisplayName',method(k));

        end

        plot(cfg.horizons, ...
            horizon_table.persistence_error_Q(1:4),'k:', ...
            'DisplayName','Field persistence');

        xlabel('Forecast steps')
        ylabel('Relative field error')
        grid on

        if panel == 1
            title('Standard reconstruction')
        else
            title('Residual-preserving reconstruction')
        end

        legend('Location','best')
        hold off

    end

    figure('Color','w','Name','Estimated DMD spectra');

    theta = linspace(0,2*pi,300);

    for k = 1:numel(models)

        subplot(2,3,k)

        plot(cos(theta),sin(theta),'k:')
        hold on

        plot(real(eigenvalues{k}),imag(eigenvalues{k}),'.')

        hold off
        axis equal
        grid on

        xlabel('Real')
        ylabel('Imaginary')
        title(method(k))

    end

end

disp('Code 33 finished. Fixed DMD models. Validation only.');
disp('No NN training was performed.');
disp('All fits use 319 pairs, rather than Code 30''s 200 pairs.');
disp('150 real dimensions is the total budget, not the rank per wavenumber.');

%% Local functions

function D = shiftBasis(M,energy,cfg,dimension)

    k = cfg.grid;
    nf = cfg.n_fit;
    nq = k/2+1;

    % A nonreal Fourier mode and its conjugate form a pair.
    weights = 2*ones(nq,1);
    weights([1 end]) = 1;

    Ffit = cell(nq,1);

    for j = 1:nq
        Ffit{j} = complex(zeros(2*k,nf));
    end

    fprintf('\nGrid dimension %d: transforming fitting snapshots...\n', ...
        dimension);

    for first = 1:cfg.batch:nf

        last = min(first+cfg.batch-1,nf);

        Q = double(M.Q(:,first:last));

        F = fft(reshape(Q,k,k,2,[]),[],dimension) ...
            ./sqrt(k);

        for j = 1:nq

            Ffit{j}(:,first:last) = ...
                modeBlock(F,j,dimension,k);

        end

        if mod(last,80) == 0

            fprintf('  Transformed fitting snapshots through %d.\n', ...
                last);

        end

    end

    clear Q F

    Ffit{1} = real(Ffit{1});
    Ffit{end} = real(Ffit{end});

    transformed_energy = zeros(1,nf);
    singular_values = cell(nq,1);

    for j = 1:nq

        transformed_energy = transformed_energy ...
            +weights(j)*sum(abs(Ffit{j}).^2,1);

        singular_values{j} = svd(Ffit{j},'econ');

        if mod(j,16) == 0 || j == nq

            fprintf('  Decomposed fitting wavenumbers through %d of %d.\n', ...
                j,nq);

        end

    end

    D.parseval_error = ...
        norm(transformed_energy-energy(1:nf)) ...
        /norm(energy(1:nf));

    assert(D.parseval_error < 1e-9, ...
        'FFT normalization or snapshot-cache check failed.');

    counts = allocateRanks(singular_values,weights,cfg.r);
    selected = find(counts > 0);

    D.B = zeros(cfg.r,cfg.n_development);
    D.A = zeros(cfg.r);
    D.shift = zeros(cfg.r);

    D.blocks = cell(numel(selected),1);

    D.parameters = 0;
    D.max_condition = 0;
    D.identified_dimensions = 0;

    block_rows = zeros(numel(selected),7);
    next = 1;

    for t = 1:numel(selected)

        j = selected(t);
        m = counts(j);
        real_mode = weights(j) == 1;

        [U,~,~] = svd(Ffit{j},'econ');
        U = U(:,1:m);

        assert(norm(U'*U-eye(m),'fro') < 1e-8);

        coefficients = U'*Ffit{j};

        [A,condition,identified] = fitMatrix( ...
            coefficients(:,1:nf-1),coefficients(:,2:nf));

        rows = next:next+weights(j)*m-1;
        next = rows(end)+1;

        phase = -2*pi*(j-1)/k;

        if real_mode

            D.B(rows,1:nf) = real(coefficients);
            D.A(rows,rows) = real(A);
            D.shift(rows,rows) = cos(phase)*eye(m);

        else

            D.B(rows,1:nf) = sqrt(2) ...
                *[real(coefficients);imag(coefficients)];

            D.A(rows,rows) = [ ...
                real(A),-imag(A); ...
                imag(A),real(A)];

            D.shift(rows,rows) = [ ...
                cos(phase)*eye(m),-sin(phase)*eye(m); ...
                sin(phase)*eye(m),cos(phase)*eye(m)];

        end

        D.blocks{t} = struct( ...
            'frequency_index',j,'U',U, ...
            'rows',rows,'real_mode',real_mode);

        D.parameters = D.parameters+weights(j)*m*m;

        D.identified_dimensions = D.identified_dimensions ...
            +weights(j)*identified;

        D.max_condition = max(D.max_condition,condition);

        residual = norm( ...
            coefficients(:,2:nf) ...
            -A*coefficients(:,1:nf-1),'fro') ...
            /max(norm(coefficients(:,2:nf),'fro'),eps);

        block_rows(t,:) = [ ...
            j-1,m,weights(j)*m,identified, ...
            condition,residual,weights(j)*m*m];

    end

    assert(next-1 == cfg.r);

    clear Ffit U coefficients

    fprintf('  Retained %d real dimensions across %d Fourier blocks.\n', ...
        cfg.r,numel(selected));

    % Project validation observations using the fixed fitting basis.
    % These coefficients provide initial states and scoring targets.
    for first = nf+1:cfg.batch:cfg.n_development

        last = min(first+cfg.batch-1,cfg.n_development);

        Q = double(M.Q(:,first:last));

        F = fft(reshape(Q,k,k,2,[]),[],dimension) ...
            ./sqrt(k);

        for t = 1:numel(D.blocks)

            block = D.blocks{t};

            coefficients = block.U' ...
                *modeBlock(F,block.frequency_index,dimension,k);

            if block.real_mode

                D.B(block.rows,first:last) = real(coefficients);

            else

                D.B(block.rows,first:last) = sqrt(2) ...
                    *[real(coefficients);imag(coefficients)];

            end

        end

    end

    D.block_table = array2table(block_rows,'VariableNames', ...
        {'wavenumber','POD_modes','real_dimensions', ...
        'rank_of_fitting_X','condition_X', ...
        'fitting_error_B','operator_parameters'});

end

function block = modeBlock(F,j,dimension,k)

    if dimension == 1
        block = reshape(F(j,:,:,:),2*k,[]);
    else
        block = reshape(F(:,j,:,:),2*k,[]);
    end

end

function counts = allocateRanks(s,weights,budget)

    % Preserve complete conjugate pairs.
    % Choose ranks using fitting energy only.

    singles = zeros(0,2);
    pairs = zeros(0,2);

    for j = 1:numel(s)

        keep = min(numel(s{j}),floor(budget/weights(j)));

        values = [ ...
            s{j}(1:keep).^2,repmat(j,keep,1)];

        if weights(j) == 1
            singles = [singles;values];
        else
            pairs = [pairs;values];
        end

    end

    [~,order] = sort(singles(:,1),'descend');
    singles = singles(order,:);

    [~,order] = sort(pairs(:,1),'descend');
    pairs = pairs(order,:);

    e1 = [0;cumsum(singles(:,1))];
    e2 = [0;2*cumsum(pairs(:,1))];

    best = -Inf;
    chosen = [];

    for n1 = 0:min(budget,size(singles,1))

        n2 = (budget-n1)/2;

        if n2 ~= floor(n2) || n2 > size(pairs,1)
            continue
        end

        score = e1(n1+1)+e2(n2+1);

        if score > best

            best = score;

            chosen = [ ...
                singles(1:n1,2); ...
                pairs(1:n2,2)];

        end

    end

    assert(isfinite(best), ...
        'Cannot allocate the requested real dimension.');

    counts = accumarray(chosen,1,[numel(s),1]);

    assert(sum(weights.*counts) == budget);

end

function [A,condition,identified] = fitMatrix(X,Y)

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

function C = modelRecord(name,A,B,parameters,condition,identified,defect)

    C = struct( ...
        'name',name,'A',A,'B',B, ...
        'parameters',parameters,'condition',condition, ...
        'identified',identified,'shift_defect',defect);

end

function row = basisStats(B,energy,cfg,parseval)

    residual = cleanEnergy(energy-sum(B.^2,1),energy);

    row = [ ...
        size(B,1), ...
        sqrt(sum(residual(1:cfg.n_fit)) ...
            /sum(energy(1:cfg.n_fit))), ...
        sqrt(sum(residual(cfg.n_fit+1:end)) ...
            /sum(energy(cfg.n_fit+1:end))), ...
        parseval];

end

function values = fieldScores(A,B,energy,field,persistence,cfg)

    H = max(cfg.horizons);
    no = numel(cfg.origins);

    truth = zeros(size(B,1),H,no);
    predicted = truth;

    projection = zeros(1,H,no);
    unresolved = projection;

    residual = cleanEnergy(energy-sum(B.^2,1),energy);

    for j = 1:no

        origin = cfg.origins(j);
        targets = origin+(1:H);

        state = B(:,origin);

        truth(:,:,j) = B(:,targets);
        projection(1,:,j) = residual(targets);

        unresolved(1,:,j) = cleanEnergy( ...
            persistence(1,:,j) ...
            -sum((B(:,origin)-B(:,targets)).^2,1), ...
            energy(targets));

        for h = 1:H

            state = A*state;
            predicted(:,h,j) = state;

        end

    end

    values = zeros(numel(cfg.horizons),5);

    for j = 1:numel(cfg.horizons)

        h = cfg.horizons(j);

        difference = predicted(:,1:h,:)-truth(:,1:h,:);
        reference = truth(:,1:h,:);

        e = norm(difference(:));
        denominator = sqrt(sum(field(:,1:h,:),'all'));

        values(j,:) = [ ...
            e/max(norm(reference(:)),eps), ...
            hypot(e,sqrt(sum(projection(:,1:h,:),'all'))) ...
                /denominator, ...
            hypot(e,sqrt(sum(unresolved(:,1:h,:),'all'))) ...
                /denominator, ...
            sqrt(sum(persistence(:,1:h,:),'all')) ...
                /denominator, ...
            sqrt(sum(projection(:,1:h,:),'all')) ...
                /denominator];

    end

end

function value = commutator(A,T)

    value = norm(A*T-T*A,'fro') ...
        /max(norm(A,'fro'),eps);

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