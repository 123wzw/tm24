from flask import Flask, render_template, jsonify, request
import sys
import os
import yaml
import numpy as np
from sklearn.manifold import TSNE
import umap
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'client'))

from fl_client import FLClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)


def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'client', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def compute_embeddings(distributions, method='tsne'):
    if len(distributions) < 2:
        return distributions

    features = []
    for dist in distributions:
        if 'distribution' in dist and dist['distribution']:
            label_dist = dist['distribution'].get('label_distribution', [])
            features.append(label_dist)
        else:
            features.append([0.0] * 10)

    features = np.array(features)

    if len(features) < 2:
        return distributions

    try:
        if method == 'tsne':
            perplexity = min(30, max(2, len(features) - 1))
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, init='pca')
            embeddings = tsne.fit_transform(features)
        else:
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=min(15, len(features) - 1))
            embeddings = reducer.fit_transform(features)

        for i, dist in enumerate(distributions):
            if method == 'tsne':
                dist['tsne_embedding'] = embeddings[i].tolist()
            else:
                dist['umap_embedding'] = embeddings[i].tolist()
    except Exception as e:
        logger.error(f"Error computing {method} embeddings: {e}")

    return distributions


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/distributions')
def get_distributions():
    task_id = request.args.get('task_id', '')
    method = request.args.get('method', 'tsne')

    config = load_config()
    coordinator_addr = config['coordinator']['address']

    client = FLClient(coordinator_addr, 'visualization_client')

    try:
        success, distributions, overall_non_iid = client.get_client_distributions(task_id)
        if success:
            distributions = compute_embeddings(distributions, method)
            return jsonify({
                'success': True,
                'distributions': distributions,
                'overall_non_iid': overall_non_iid
            })
        else:
            return jsonify({'success': False, 'message': 'Failed to get distributions'})
    finally:
        client.close()


@app.route('/api/tasks')
def get_tasks():
    config = load_config()
    coordinator_addr = config['coordinator']['address']

    client = FLClient(coordinator_addr, 'visualization_client')

    try:
        success, tasks, total = client.list_tasks()
        if success:
            return jsonify({
                'success': True,
                'tasks': tasks,
                'total': total
            })
        else:
            return jsonify({'success': False, 'message': 'Failed to get tasks'})
    finally:
        client.close()


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)
