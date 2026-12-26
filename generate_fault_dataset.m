function T = generate_fault_dataset(casesPerClass)
% GENERATE_FAULT_DATASET  Generate labelled measurements from your own model.
%
% Open and save Transmission_Fault_AI.slx before calling this function.
%   generate_fault_dataset(1)    % pilot: 11 independent simulations
%   generate_fault_dataset(40)   % 440 simulations (after pilot validation)
%
% CSV: one row / simulation, NOT one row / time sample.
% Features: fundamental 50 Hz RMS phasors, in V and A, from 0.24-0.28 s.
% Grounded faults: R_pn = 0.01 ohm, R_ng sampled in [0.1, 30] ohm.
% Ungrounded faults: sampled R_pn per affected phase; R_ng not used.
% Normal case: fault start is moved beyond the simulation stop time.
% Line sections total 100 km. Parameters are temporary SimulationInput
% overrides; the saved Simulink model is not overwritten.
% Initial version intentionally keeps source and load settings fixed.
% Do not use these results to claim performance on an actual power grid.

if nargin < 1
    casesPerClass = 1;
end
validateattributes(casesPerClass, {'numeric'}, {'scalar','integer','positive','finite'});
mdl = 'Transmission_Fault_AI';
load_system(mdl);
rng(2026,'twister');

% Locate both line blocks, including names containing line breaks.
b = find_system(mdl,'SearchDepth',1,'Type','Block');
clean = regexprep(string(b),'\s','');
L = b(contains(clean,'TransmissionLine(Three-Phase)'));
assert(numel(L)==2, 'Expected exactly two Transmission Line (Three-Phase) blocks.');
p = cellfun(@(x) get_param(x,'Position'), L,'UniformOutput',false);
[~,idx] = sort(cellfun(@(x) x(1),p));
L = L(idx);  % Left line is the sending-side line in this model.
f = [mdl '/Fault (Three-Phase)'];

% Detect the actual length parameter rather than guessing a display name.
names = string(fieldnames(get_param(L{1},'DialogParameters')));
if any(names == "length")
    len = 'length';
else
    possible = names(contains(lower(names),'length') & ...
        ~endsWith(names,["_unit","_conf"]));
    assert(numel(possible)==1, ...
        'Could not uniquely find the line length parameter: inspect DialogParameters.');
    len = char(possible);
end
for j=1:2
    unit = string(get_param(L{j},[len '_unit']));
    assert(unit=="km",'Both transmission line length units must be km.');
end

% Resolve the real enum values supplied by installed Simscape Electrical.
opts = string(get_param(f,'options@fault_type_option'));
opts = opts(:);
labels = ["Normal","AG","BG","CG","AB","BC","CA","ABG","BCG","CAG","ABC"];
modes = strings(size(labels));
for k = 2:numel(labels)
    key = lower(labels(k));
    matches = endsWith(lower(opts),"."+key);
    if ~any(matches) && key=="ca"
        matches = endsWith(lower(opts),".ac");
    elseif ~any(matches) && key=="cag"
        matches = endsWith(lower(opts),".acg");
    end
    assert(nnz(matches)==1, 'Cannot resolve fault type %s. Check the enum options.',labels(k));
    modes(k)=opts(matches);
end
modes(1)=modes(2);  % AG configured, but never triggered in normal runs.

% Verify the four recorded signals before launching simulations.
w = find_system(mdl,'SearchDepth',1,'BlockType','ToWorkspace');
logged = string(cellfun(@(x) get_param(x,'VariableName'),w,'UniformOutput',false));
signals = ["Vs","Is","Vr","Ir"];
assert(all(ismember(signals,logged)), ...
    'Four To Workspace blocks must use variable names Vs, Is, Vr and Ir.');
for j=1:numel(w)
    if ismember(string(get_param(w{j},'VariableName')),signals)
        assert(strcmpi(get_param(w{j},'SaveFormat'),'Timeseries'), ...
            'Set each relevant To Workspace block Save format to Timeseries.');
    end
end

% Create feature column names. Values are not derived from scenario labels.
phases = ["A","B","C"];
features = strings(1,48);
n=0;
for s=signals
    for a=phases
        for suffix=["re","im","pre_re","pre_im"]
            n=n+1;
            features(n)=s+"_"+a+"_"+suffix;
        end
    end
end
N=numel(labels)*casesPerClass;
metadata = ["scenario_id","fault_type","fault_km","R_pn_ohm","R_ng_ohm", ...
    "line1_km","line2_km"];
T = table('Size',[N,numel(metadata)+numel(features)], ...
    'VariableTypes',[{'string','string'}, repmat({'double'},1,5+numel(features))], ...
    'VariableNames',cellstr([metadata features]));

% A new file per run; no accidental overwrite of earlier measurements.
folder = fileparts(mfilename('fullpath'));
if casesPerClass==1
    prefix='fault_dataset_pilot';
else
    prefix='fault_dataset';
end
stamp = datestr(now,'yyyymmdd_HHMMSS');
outfile=fullfile(folder,[prefix '_' stamp '.csv']);
fprintf('Preparing %d simulations. CSV: %s\n',N,outfile);
fprintf('The full batch may take time; progress is printed for each case.\n');

% Fit a 50 Hz sinusoid plus a DC term over exactly two full cycles.
tpre=(0.14:1e-4:0.1799)';
tdur=(0.24:1e-4:0.2799)';
r=0;
for k=1:numel(labels)
    for j=1:casesPerClass
        if casesPerClass==1
            d=50;  % First pilot uses the known 50 km circuit.
            rf=1;
        else
            d=5+90*rand;
            rf=exp(log(0.1)+(log(30)-log(0.1))*rand);
        end
        if labels(k)=="Normal"
            start=1;              % Outside 0-0.4 s, so no fault occurs.
            actual=NaN;
            rpn=0.01;
            rngnd=1;
            mpn=NaN;
            mng=NaN;
        elseif endsWith(labels(k),"G")
            start=0.2;
            actual=d;
            rpn=0.01;
            rngnd=rf;
            mpn=rpn;
            mng=rngnd;
        else
            start=0.2;
            actual=d;
            rpn=rf;
            rngnd=1;             % Not used in ungrounded modes.
            mpn=rpn;
            mng=NaN;
        end
        fprintf('[%d/%d] %s, line sections %.2f + %.2f km ... ', ...
            r+1,N,labels(k),d,100-d);
        s = Simulink.SimulationInput(mdl);
        s = setModelParameter(s,'StopTime','0.4','SolverType','Variable-step', ...
            'MaxStep','1e-4','ReturnWorkspaceOutputs','on');
        s = setBlockParameter(s,L{1},len,num2str(d,16));
        s = setBlockParameter(s,L{2},len,num2str(100-d,16));
        s = setBlockParameter(s,f,'fault_type_option',char(modes(k)));
        s = setBlockParameter(s,f,'fault_start_time',num2str(start,16));
        s = setBlockParameter(s,f,'fault_duration','0.1');
        s = setBlockParameter(s,f,'R_pn_fault',num2str(rpn,16));
        if labels(k)=="Normal" || endsWith(labels(k),"G")
            s = setBlockParameter(s,f,'R_ng_fault',num2str(rngnd,16));
        end
        try
            out = sim(s);
            assert(isempty(out.ErrorMessage),'Simulation reported: %s',out.ErrorMessage);
            vals=zeros(1,numel(features));
            ii=0;
            for sig=signals
                ts=out.get(char(sig));
                post=estimatePhasor(ts,tdur);
                pre=estimatePhasor(ts,tpre);
                for ph=1:3
                    vals(ii+(1:4))=[real(post(ph)),imag(post(ph)),real(pre(ph)),imag(pre(ph))];
                    ii=ii+4;
                end
            end
            assert(all(isfinite(vals)), 'A recorded feature is not finite.');
            r=r+1;
            T.scenario_id(r)=sprintf('%s_%04d',labels(k),j);
            T.fault_type(r)=labels(k);
            T{r,3:7}=[actual,mpn,mng,d,100-d];
            T{r,8:end}=vals;
            % Checkpoint after each successfully simulated case.
            writetable(T(1:r,:),outfile);
            fprintf('OK\n');
        catch ME
            fprintf('FAILED\n');
            if r>0
                fprintf('The %d completed cases remain in %s\n',r,outfile);
            end
            rethrow(ME);
        end
    end
end
fprintf('\nDONE: %d of %d cases saved.\n%s\n',r,N,outfile);
fprintf('Pilot data checks the simulation pipeline only, not AI accuracy.\n');
if casesPerClass>1
    fprintf('For ML, use only phasor columns as inputs; hold out entire scenarios.\n');
end
end

function p = estimatePhasor(ts,tq)
% Accept either time-first or time-last data from a three-phase timeseries.
assert(isa(ts,'timeseries'),'Expected Timeseries data from To Workspace.');
t=double(ts.Time(:));
y=double(squeeze(ts.Data));
if size(y,1)~=numel(t) && size(y,2)==numel(t)
    y=y.';
end
assert(size(y,1)==numel(t)&&size(y,2)==3,'Expected three measured phases.');
% Simscape can log several samples at the same event time. Keep the last.
[t,idx]=unique(t,'last');
y=y(idx,:);
assert(t(1)<=tq(1) && t(end)>=tq(end),'Signal ends before required analysis window.');
u=interp1(t,y,tq,'linear');    % Common time base for all measurements.
assert(all(isfinite(u),'all'),'Missing or non-finite measured samples.');
A=[cos(2*pi*50*tq),sin(2*pi*50*tq),ones(size(tq))];
coef=A\u;
p=(coef(1,:)-1i*coef(2,:))/sqrt(2); % RMS cosine-reference phasor.
end
