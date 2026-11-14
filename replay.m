% Same recipe as replay.py, in MATLAB / GNU Octave (stream of rng('default'), seed 5489).
%   ISI[t]           = 1 + u(k + t)                    (u is 1-based here; k = isi_offset)
%   blockposition[t] = rank of u(k-59+t-1 ...) among u(k-59 : k)   (Exp2 datasets, 60 trials)
%   rating[t]        = -50 + 100 * u(k + N + t)        (N = 96 Exp1, 60 Exp2)
% Claimed: ISI (all trials of the 78 participants), blockposition (Exp2 participants),
% rating of the two participants whose whole rating column equals the stream.
pubfile = 'Scientific-Reports-2018-PMC6138714-10.1038--s41598-018-30680-7-regret-risk-ratings.csv';
if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
P = dlmread(pubfile, ',', 1, 0);   % supplement,subj,trial,condition,block,blockposition,...,rating(17),...,ISI(20)
O = dlmread('stream_offsets.csv', ',', 1, 0);   % supplement,subj,session_trials,n_rows,isi_offset,n_solutions
u = rand(max(O(:,5) + 2 * O(:,3)) + 1, 1);
TOL = 0.005 + 1e-9;
okISI = 0; nISI = 0; okBP = 0; nBP = 0; okR = 0; nR = 0; otherEq = 0; otherN = 0;
for i = 1:size(O, 1)
  sup = O(i,1); subj = O(i,2); N = O(i,3); k = O(i,5);
  rows = P(:,1) == sup & P(:,2) == subj;
  t = P(rows, 3); isi = P(rows, 20); rat = P(rows, 17); bp = P(rows, 6);
  gI = 1 + u(k + t);                      % u(k+t) is 0-based position k+t-1
  okISI = okISI + nnz(abs(isi - gI) <= TOL); nISI = nISI + numel(t);
  if N == 60
    v = u(k - 59 : k);                    % 0-based positions k-60 .. k-1
    [~, ix] = sort(v); rk = zeros(60, 1); rk(ix) = 1:60;
    okBP = okBP + nnz(bp == rk(t)); nBP = nBP + numel(t);
  end
  gR = -50 + 100 * u(k + N + t);
  eq = abs(rat - gR) <= TOL;
  if (sup == 6 && subj == 31) || (sup == 7 && subj == 5)
    okR = okR + nnz(eq); nR = nR + numel(t);
  else
    otherEq = otherEq + nnz(eq); otherN = otherN + numel(t);
  end
end
fprintf('ISI: %d of %d claimed values reproduced\n', okISI, nISI);
fprintf('blockposition: %d of %d claimed values reproduced\n', okBP, nBP);
fprintf('rating (participants 5 and 31): %d of %d claimed values reproduced\n', okR, nR);
fprintf('not claimed: %d of %d rating cells of the other participants also equal the stream\n', otherEq, otherN);
fprintf('\n%d of %d claimed values reproduced in MATLAB/Octave.\n', okISI + okBP + okR, nISI + nBP + nR);
