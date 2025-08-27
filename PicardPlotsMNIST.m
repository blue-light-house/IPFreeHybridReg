% Plots the Picard plot
% AV 2025-07-16

% Loads the data
load('MNISTload_OLD.mat', 'standardizedMNISTfull', 'trainingLabels')

% Gets random permutation and samples that much from MNIST and labels
numSamples = 2^10;
projectDim = 2^9;

randomOrder = randperm(60000);
loadedLabels = load("MNISTload_OLD.mat", "trainingLabels").trainingLabels(randomOrder(1:numSamples),:);
standardizedMNIST = load("MNISTload_OLD.mat", "standardizedMNISTfull").standardizedMNISTfull(randomOrder(1:numSamples),:);

% Sets dimension to project to and uses picardRandomProject to project
projectedTraining = BWrandomProject(standardizedMNIST, projectDim, "relu");

% Converts training labels for use
B = BWconvertOutputVector(loadedLabels, 10);

% SVD decomposition
[U, S, V] = svd(projectedTraining, 'econ');
sigma_i = diag(S);

% Compute Fourier coefficients (|u_j^T c|)
fourier = abs(U' * B(:,1)); % USING CLASS ONE OF THE LABELS (B)
fourier_ratio = fourier ./ sigma_i;

% Plotting the Picard plot
figure;
hold on;
semilogy(sigma_i, 'DisplayName', '\sigma_i');
semilogy(fourier, 'DisplayName', '|u_j^T c|');
semilogy(fourier_ratio, 'DisplayName', '|u_j^T c| / \sigma_i');
set(gca, 'YScale', 'log');   % <-- Force log scale
legend;
title(['Picard Plot for m = ', num2str(projectDim), ' projected features'])
xlabel('Index');
ylabel('Magnitude (log scale)');

