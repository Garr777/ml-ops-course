# Локальный GitLab для проверки пайплайна

GitHub Actions локально не запустить, поэтому `.gitlab-ci.yml` повторяет те же проверки, что
`.github/workflows`: линтер, тесты, пайплайн с метриками в merge request, сборка и проверка образа,
релиз по тегу с SBOM.

```bash
cp gitlab/.env.example gitlab/.env            # задать GITLAB_ROOT_PASSWORD
docker compose -f gitlab/docker-compose.yml up -d
python -m scripts.setup_gitlab                # после первого старта, 3–5 минут
git remote add gitlab http://localhost:8929/root/churn-mlops.git
git push gitlab main
python -m scripts.setup_gitlab --protect      # после первого push
```

GitLab: http://localhost:8929, вход `root`, пароль в `gitlab/.env`. Реестр образов: `localhost:5050`.

Остановить: `docker compose -f gitlab/docker-compose.yml stop`. GitLab занимает около 4 ГБ памяти.

**Безопасность.** Раннеру отдан Docker-сокет хоста, чтобы собирать образы. Любое задание CI получает
фактически права администратора на этой машине: запускать здесь можно только свой код. Порты открыты
только на `127.0.0.1`.

В бесплатном GitLab CE нельзя сделать одобрение ревьюера обязательным. Защита `main` здесь — запрет прямого
push и обязательный зелёный пайплайн.
