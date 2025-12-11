# Frontend (Vite + Vue 3 + TypeScript + Element Plus)

This folder contains a minimal scaffold for migrating the current Django-rendered front-end to a Vue 3 SPA using Vite, TypeScript and Element Plus.

Quick start (Windows PowerShell):

```powershell
cd d:\pythonProject2\frontend
npm install
npm run dev
```

Build for production (outputs to Django static folder configured in `vite.config.ts`):

```powershell
npm run build
```

Notes:

- The `vite.config.ts` default build `outDir` is set to `../flow_reactor_project-9.0/static/frontend`. Adjust if your Django static directory differs.
- The example includes a `ReactionTable.vue` that reproduces the table-based editor behavior using Element Plus components. It is not yet wired to backend API calls; next steps are to implement the API client and integrate `submitAnalysis` behavior.
