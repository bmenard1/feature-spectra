# CLAUDE.md - AI Assistant Guide for feature-spectra

This document provides essential context for AI assistants working on the feature-spectra project.

## Project Overview

**Project Name:** feature-spectra
**Status:** Initial development phase
**Repository:** Newly initialized, ready for development

## Current State

The repository is in its initial state with minimal structure:

```
feature-spectra/
├── README.md          # Project title
├── CLAUDE.md          # This file - AI assistant guide
└── .git/              # Git version control
```

## Development Guidelines

### Git Workflow

1. **Branch Naming:** Feature branches should follow the pattern `claude/<feature-name>-<session-id>` for AI-assisted development
2. **Commits:** Use clear, descriptive commit messages following conventional commit format:
   - `feat:` for new features
   - `fix:` for bug fixes
   - `docs:` for documentation changes
   - `refactor:` for code refactoring
   - `test:` for adding or updating tests
   - `chore:` for maintenance tasks
3. **Push:** Always use `git push -u origin <branch-name>` for initial pushes

### Code Style

When code is added to this project, follow these conventions:

1. **Clarity over cleverness:** Write readable, maintainable code
2. **Documentation:** Add docstrings/comments for complex logic
3. **Testing:** Include tests for new functionality
4. **Security:** Avoid introducing vulnerabilities (OWASP top 10)

### File Organization (Recommended Structure)

As the project grows, organize files as follows:

```
feature-spectra/
├── src/               # Source code
│   ├── core/          # Core functionality
│   ├── utils/         # Utility functions
│   └── ...
├── tests/             # Test files
├── docs/              # Documentation
├── config/            # Configuration files
├── scripts/           # Build/utility scripts
├── README.md          # Project documentation
├── CLAUDE.md          # AI assistant guide
└── .gitignore         # Git ignore rules
```

## AI Assistant Instructions

### When Working on This Repository

1. **Read before modifying:** Always read existing files before making changes
2. **Minimal changes:** Make only the changes required for the task
3. **No over-engineering:** Keep solutions simple and focused
4. **Track progress:** Use todo lists for multi-step tasks
5. **Commit incrementally:** Make small, logical commits

### What to Avoid

- Adding unnecessary features or "improvements" beyond the request
- Creating files unless absolutely necessary
- Making assumptions about unread code
- Introducing security vulnerabilities
- Adding excessive comments or documentation to unchanged code

### Project-Specific Notes

<!-- Add project-specific notes here as the project develops -->

- Technology stack: TBD
- Build system: TBD
- Testing framework: TBD
- Deployment: TBD

## Quick Reference

### Common Commands

```bash
# Git operations
git status                     # Check current state
git add <files>                # Stage changes
git commit -m "type: message"  # Commit with message
git push -u origin <branch>    # Push to remote

# TODO: Add project-specific commands as they are established
```

### Key Files

| File | Purpose |
|------|---------|
| `README.md` | Project documentation |
| `CLAUDE.md` | AI assistant guide (this file) |

## Updating This Document

This CLAUDE.md should be updated when:

- New technologies or frameworks are added
- Build/test commands are established
- Important conventions are decided
- Project structure changes significantly

---

*Last updated: 2026-01-23*
