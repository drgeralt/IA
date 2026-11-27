#!/usr/bin/env bash
# Script para executar o agente Q-Learning (CLI) ou interface Streamlit (--ui)
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$DIR"

if [ ! -d "venv" ]; then
    echo "Criando ambiente virtual..."
    python3 -m venv venv
    ./venv/bin/pip install --upgrade pip
    ./venv/bin/pip install -r requirements.txt
fi

source venv/bin/activate

if [ "$1" = "--ui" ]; then
    shift
    streamlit run app.py "$@"
else
    python3 main.py "$@"
fi
