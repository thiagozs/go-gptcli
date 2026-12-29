# go-gptcli — use `make` ou `make help` para ver os alvos.

GO        ?= go
BIN_NAME  := gptcli
BIN_DIR   := bin
BIN       := $(BIN_DIR)/$(BIN_NAME)
PKG       := .
IMAGE     ?= gptcli:latest
MODEL     ?= gpt-6.1-terra

INSTALL_DIR ?= $(HOME)/.local/bin
CONFIG_DIR  ?= $(HOME)/.config/gptcli

LDFLAGS     := -s -w
BUILD_FLAGS := -trimpath -ldflags '$(LDFLAGS)'
GO_SOURCES  := $(shell find . -name '*.go' -not -path './.gocache/*')

.DEFAULT_GOAL := help
.PHONY: help all build rebuild install uninstall clean fmt vet tidy test race cover check \
        run config doctor docker-build docker-run

##@ Ajuda
help: ## Mostra esta ajuda
	@awk 'BEGIN {FS = ":.*## "; printf "\nUso: make \033[36m<alvo>\033[0m\n"} \
		/^##@/ {printf "\n\033[1m%s\033[0m\n", substr($$0, 5)} \
		/^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nVariáveis: GO=$(GO) MODEL=$(MODEL) INSTALL_DIR=$(INSTALL_DIR) IMAGE=$(IMAGE)\n\n"

##@ Build
all: check build ## Valida (fmt/vet/test) e compila

$(BIN): go.mod go.sum $(GO_SOURCES)
	@mkdir -p $(BIN_DIR)
	$(GO) build $(BUILD_FLAGS) -o $(BIN) $(PKG)

build: $(BIN) ## Compila para bin/gptcli

rebuild: clean build ## Limpa e compila do zero

install: build ## Instala o binário em INSTALL_DIR (padrão ~/.local/bin)
	@mkdir -p $(INSTALL_DIR)
	install -m 0755 $(BIN) $(INSTALL_DIR)/$(BIN_NAME)
	@echo "Instalado em $(INSTALL_DIR)/$(BIN_NAME)"

uninstall: ## Remove o binário instalado (mantém a config)
	@rm -f $(INSTALL_DIR)/$(BIN_NAME)
	@echo "Removido $(INSTALL_DIR)/$(BIN_NAME)"

clean: ## Remove bin/ e artefatos de cobertura
	rm -rf $(BIN_DIR)/$(BIN_NAME) coverage.out

##@ Qualidade
fmt: ## Formata o código (go fmt)
	$(GO) fmt ./...

vet: ## Análise estática (go vet)
	$(GO) vet ./...

test: ## Roda os testes
	$(GO) test ./...

race: ## Roda os testes com detector de data race
	$(GO) test -race ./...

cover: ## Testes com cobertura (resumo por função)
	$(GO) test -coverprofile=coverage.out ./...
	$(GO) tool cover -func=coverage.out | tail -n 1

check: ## Falha se houver arquivo sem gofmt, depois vet + test
	@out="$$(gofmt -l $(GO_SOURCES))"; \
		if [ -n "$$out" ]; then echo "Sem gofmt:"; echo "$$out"; exit 1; fi
	@$(MAKE) --no-print-directory vet test

tidy: ## Ajusta go.mod/go.sum (go mod tidy)
	$(GO) mod tidy

##@ Execução
run: build ## Executa um prompt de teste (requer OPENAI_API_KEY)
	@test -n "$$OPENAI_API_KEY" || { echo "Defina OPENAI_API_KEY"; exit 1; }
	./$(BIN) --model $(MODEL) "hello from Makefile"

config: ## Cria ~/.config/gptcli/config.yaml se não existir
	@if [ -f $(CONFIG_DIR)/config.yaml ]; then \
		echo "Config já existe em $(CONFIG_DIR)/config.yaml (não alterada)"; \
	else \
		mkdir -p -m 700 $(CONFIG_DIR); \
		sed 's|^api_key: .*|api_key: ""|' examples/config.yaml > $(CONFIG_DIR)/config.yaml; \
		chmod 600 $(CONFIG_DIR)/config.yaml; \
		echo "Config criada em $(CONFIG_DIR)/config.yaml"; \
	fi

doctor: ## Diagnostica instalação, config e chave de API
	@command -v $(GO) >/dev/null && $(GO) version || echo "FALTA: go"
	@if [ -x $(INSTALL_DIR)/$(BIN_NAME) ]; then echo "OK: binário em $(INSTALL_DIR)/$(BIN_NAME)"; else echo "FALTA: binário (make install)"; fi
	@if [ -f $(CONFIG_DIR)/config.yaml ]; then echo "OK: config em $(CONFIG_DIR)/config.yaml ($$(stat -c %a $(CONFIG_DIR)/config.yaml))"; else echo "FALTA: config (make config)"; fi
	@if [ -n "$$OPENAI_API_KEY" ]; then echo "OK: OPENAI_API_KEY definida"; \
		elif grep -qE '^api_key: *"[^"]+"' $(CONFIG_DIR)/config.yaml 2>/dev/null; then echo "OK: api_key no config.yaml"; \
		else echo "FALTA: chave de API (OPENAI_API_KEY ou config.yaml)"; fi

##@ Docker
docker-build: ## Constrói a imagem Docker (IMAGE=...)
	docker build -t $(IMAGE) .

docker-run: ## Roda um prompt de teste no container (requer OPENAI_API_KEY)
	@test -n "$$OPENAI_API_KEY" || { echo "Defina OPENAI_API_KEY"; exit 1; }
	docker run --rm -it -e OPENAI_API_KEY="$$OPENAI_API_KEY" $(IMAGE) --model $(MODEL) "teste docker"
